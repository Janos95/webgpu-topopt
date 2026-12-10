// Fast volume ray marcher for the 3D design field phi. Same image as src/render3d.js (same shading, opacity model,
// display smoothing, supports, load arrows, camera) at about a quarter of the GPU time: 1.2-1.4 ms instead of
// 4.6-4.9 ms per frame at 512x256x256 and 1280x720 (RTX 4070 Ti SUPER, converged designs; see scratch/fable/render3d).
//  - Volume prep is two compute passes plus a tiny one, with no buffer->texture copy:
//      pack   the separable [1 2 1]/4 display blur as one fused 27-tap pass that reads the solver's phi buffer directly
//             (sliding window: an invocation covers 4x4x8 cells and shares its loads) and writes phi as bytes;
//      grad   the central difference over +-2 cells, which render3d.js takes with 6 extra texture samples per ray
//             step, is computed once per cell and stored with phi in one rgba8unorm 3D texture (rgb = difference,
//             a = phi). Trilinear filtering commutes with the difference, so one sample returns what the 7 samples
//             did, up to 8-bit rounding (dithered, so it does not bias opacity or normals). The one place where
//             the two differ, the half cell next to a domain face, falls back to two samples per affected axis;
//      bricks max of phi over each 8^3 brick plus a 1-cell halo.
//  - Primary and shadow rays step over empty bricks with a 3D DDA. Samples stay on the lattice t0 + k*dt of the
//    original marcher, and a skipped primary sample is one the original ignores too (sigma*dt <= 1e-4), so
//    skipping does not change the image. For shadow rays the skipped optical depth is bounded by 0.002.
//  - Load arrows: rays that miss the arrows' bounding box skip the sphere trace, and the distance function skips
//    arrows that cannot be the nearest (both give the same hit distance as the original).
//  - Output goes into a storage buffer (encode/read, as before) or straight into a texture with no buffer copy:
//    a storage texture (encodeToStorage) or any color attachment such as the canvas texture (encodeTo).
// What is shown is still the raw iterate phi with the same display smoothing; no thresholding or cleanup.
// Only core WebGPU features are used. Memory at 512x256x256: 168 MB (render3d.js: 402 MB).
// Verified against render3d.js in scratch/fable/render3d/verify.mjs: with volume 'r32float', brick 0 and
// accumulateT the image is identical bit for bit; bricks change no pixel; the default rgba8 volume differs by
// 0.02-0.05 of an 8-bit level on average.

export class VolumeRendererFast {
  // volume: 'rgba8' (default) | 'r32float' (reference precision: float volume, gradient from 6 extra samples as in
  //         render3d.js; slow, for image comparisons)
  // brick: brick edge in cells for empty-space skipping (multiple of 4; 0 = no skipping)
  // accumulateT: verification only (needs brick: 0): step t by repeated t += dt like render3d.js instead of
  //         t0 + k * dt, which reproduces its float rounding of the sample positions bit for bit
  constructor(device, solver, { width = 1280, height = 720, smooth = 1, volume = 'rgba8', brick = 8, accumulateT = false } = {}) {
    this.device = device; this.s = solver; this.W = width; this.H = height; this.smooth = smooth; this.volume = volume; this.brick = brick;
    const { nelx: nx, nely: ny, nelz: nz } = solver;
    if (volume !== 'rgba8' && volume !== 'r32float') throw new Error(`unknown volume mode ${volume}`);
    if (nx % 4) throw new Error('nelx must be a multiple of 4');
    if (brick % 4) throw new Error('brick must be a multiple of 4 (or 0)');
    if (accumulateT && brick) throw new Error('accumulateT needs brick: 0');
    this.acc = accumulateT;
    const ref = volume === 'r32float';
    this.filterable = !ref || device.features.has('float32-filterable');
    const N = nx * ny * nz, S = GPUBufferUsage.STORAGE, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, TU = GPUTextureUsage;
    // VB: display volume in row layout. rgba8: one byte per cell (4 cells per u32). r32float: f32 per cell, rows padded
    // to 256 bytes for the buffer->texture copy.
    this.rowWords = ref ? Math.ceil(nx / 64) * 64 : nx / 4;
    this.VB = device.createBuffer({ size: this.rowWords * 4 * ny * nz, usage: S | GPUBufferUsage.COPY_SRC });
    this.tex = device.createTexture({ size: [nx, ny, nz], dimension: '3d', format: ref ? 'r32float' : 'rgba8unorm', usage: TU.TEXTURE_BINDING | (ref ? TU.COPY_DST : TU.STORAGE_BINDING) });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
    this.out = device.createBuffer({ size: width * height * 4, usage: S | GPUBufferUsage.COPY_SRC });
    this.rb = device.createBuffer({ size: width * height * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.U = device.createBuffer({ size: 320, usage: U });
    // brick grid: one u32 per brick, low 8 bits = ceil(255 * max of the display volume over the brick + 1-cell halo)
    this.bd = brick ? [Math.ceil(nx / brick), Math.ceil(ny / brick), Math.ceil(nz / brick)] : [1, 1, 1];
    this.BR = device.createBuffer({ size: this.bd[0] * this.bd[1] * this.bd[2] * 4, usage: S | GPUBufferUsage.COPY_DST });
    if (!brick) device.queue.writeBuffer(this.BR, 0, new Uint32Array([255]));
    this.PU = device.createBuffer({ size: 32, usage: U });
    device.queue.writeBuffer(this.PU, 0, new Uint32Array([nx, ny, nz, this.rowWords, ...this.bd, brick || 1]));
    const cp = code => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
    const bg = (pipe, entries) => device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries.map((resource, binding) => ({ binding, resource })) });
    this._bg = bg;
    // pack: the last blur round (or a plain copy for smooth = 0) fused with quantize + pack
    this.pack = cp(packCode(ref, smooth > 0));
    this.packGroups = smooth > 0 ? [Math.ceil(nx / 32), Math.ceil(ny / 32), Math.ceil(nz / 8)] : [Math.ceil(nx / 16), Math.ceil(ny / 8), Math.ceil(nz / 8)];
    this.packBG = new Map();
    // smooth >= 2: the first smooth-1 rounds run as separable f32 passes like render3d.js (allocated only then)
    if (smooth > 1) {
      this.B = [0, 1].map(() => device.createBuffer({ size: N * 4, usage: S }));
      this.blur = [0, 1, 2].map(ax => cp(blurCode(ax)));
      this.blurGroups = Math.ceil(N / 256);
      this.blurBG = new Map();
    }
    if (!ref) {
      this.grad = cp(gradCode());
      this.gradBG = bg(this.grad, [{ buffer: this.PU }, { buffer: this.VB }, this.tex.createView()]);
    }
    if (brick) {
      this.bricks = cp(brickCode(ref));
      this.bricksBG = bg(this.bricks, [{ buffer: this.PU }, { buffer: this.VB }, { buffer: this.BR }]);
    }
    this.pipe = cp(marchCode(ref, this.filterable, 'compute', this.acc));
    this.bg = bg(this.pipe, [{ buffer: this.U }, this.tex.createView(), this.sampler, { buffer: this.out }, { buffer: this.BR }]);
    this.rp = new Map(); // render pipelines by target format (encodeTo)
    this.sp = new Map(); // compute pipelines by storage texture format (encodeToStorage)
  }
  // cam: {az, el (radians), dist, fov (deg), target [x,y,z], sigma, power} in domain units (height = 1); load: {cx, cy, cz, w, wz, F}
  // supports: [{rect: [x0,y0,z0,x1,y1,z1]}] normalized (up to 4), drawn as hatched violet slabs
  setView(cam, load, supports = [{ rect: [0, 0, 0, 0, 1, 1] }]) {
    const s = this.s, Lx = s.nelx / s.nely, Lz = s.nelz / s.nely;
    const tgt = cam.target || [Lx / 2, 0.45, Lz / 2];
    const eye = [tgt[0] + cam.dist * Math.cos(cam.el) * Math.sin(cam.az), tgt[1] + cam.dist * Math.sin(cam.el), tgt[2] + cam.dist * Math.cos(cam.el) * Math.cos(cam.az)];
    const sub = (a, b) => a.map((v, i) => v - b[i]), nrm = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const fw = nrm(sub(tgt, eye)), rt = nrm(cross(fw, [0, 1, 0])), up = cross(rt, fw);
    const t = Math.tan((cam.fov || 30) * Math.PI / 360);
    const light = nrm([-0.45, 1.0, 0.65]);
    const sigma = cam.sigma ?? 12, power = cam.power ?? 8;
    const f = new Float32Array(80);
    f.set([...eye, Lx], 0); f.set([...fw, Lz], 4); f.set([...rt, t * this.W / this.H], 8); f.set([...up, t], 12);
    f.set([...light, 1 / s.nely], 16);
    const hx = load.w * Lx / 2, hz = load.wz !== undefined ? load.wz * Lz / 2 : hx;
    f.set([load.cx * Lx, load.cy, load.cz * Lz, hx], 20);
    f.set([this.W, this.H, sigma, power], 24);
    const sup = supports.slice(0, 4);
    const na = hh => Math.max(3, Math.min(5, Math.round(2 * hh / 0.3) + 1)); // arrows per axis
    f.set([hz, na(hz), sup.length, na(hx)], 28);
    const pad = 0.006;
    sup.forEach((sp, k) => {
      const [x0, y0, z0, x1, y1, z1] = sp.rect;
      f.set([x0 * Lx - pad, y0 - pad, z0 * Lz - pad, 0], 32 + 4 * k);
      f.set([x1 * Lx + pad, y1 + pad, z1 * Lz + pad, 0], 48 + 4 * k);
    });
    // Empty-brick thresholds on the brick value m = ceil(255 * max). Half a level of margin covers filter rounding.
    //  primary: the marcher ignores a sample when sigma(phi) * dt <= 1e-4 (dt = 0.3 cells), i.e. phi <= (1e-4 / (0.3 A))^(1/p)
    //  shadow: 400 steps of 1.5 cells through phi <= phiS add at most 0.002 of optical depth
    const thr = x => Math.floor(255 * x - 0.5);
    f.set([thr((1e-4 / (0.3 * sigma)) ** (1 / power)), thr((0.002 / (600 * sigma)) ** (1 / power)), this.brick || 1e9, 0], 64);
    // bounding box of the load arrows (cone radius 0.022, height 0.2 above the load point)
    const ax = Math.max(hx, 0.02) + 0.024, az = Math.max(hz, 0.02) + 0.024;
    f.set([load.cx * Lx - ax, load.cy - 0.002, load.cz * Lz - az, 0], 68);
    f.set([load.cx * Lx + ax, load.cy + 0.202, load.cz * Lz + az, 0], 72);
    f.set([...this.bd, 0], 76);
    this.device.queue.writeBuffer(this.U, 0, f);
  }
  // Volume prep: phi -> display volume texture + brick grid. Needed once per change of phi (not per camera move).
  // ts: optional stage => GPUComputePassTimestampWrites (profiling)
  encodeVolume(enc, ts) {
    const s = this.s, { nelx: nx, nely: ny, nelz: nz } = s;
    let src = s.phi;
    if (this.smooth > 1) {
      const bp = enc.beginComputePass({ timestampWrites: ts?.('blur') });
      let k = 0;
      for (let pass = 0; pass < this.smooth - 1; pass++) for (let ax = 0; ax < 3; ax++) {
        const dst = this.B[k++ % 2], key = `${ax}|${src === s.phi ? 'phi' : src === this.B[0] ? 0 : 1}`;
        if (!this.blurBG.has(key)) this.blurBG.set(key, this._bg(this.blur[ax], [{ buffer: this.PU }, { buffer: src }, { buffer: dst }]));
        bp.setPipeline(this.blur[ax]); bp.setBindGroup(0, this.blurBG.get(key));
        bp.dispatchWorkgroups(Math.min(this.blurGroups, 65535), Math.ceil(this.blurGroups / 65535));
        src = dst;
      }
      bp.end();
    }
    if (!this.packBG.has(src)) this.packBG.set(src, this._bg(this.pack, [{ buffer: this.PU }, { buffer: src }, { buffer: this.VB }]));
    const p = enc.beginComputePass({ timestampWrites: ts?.('pack') });
    p.setPipeline(this.pack); p.setBindGroup(0, this.packBG.get(src)); p.dispatchWorkgroups(...this.packGroups);
    p.end();
    if (this.grad) {
      const g = enc.beginComputePass({ timestampWrites: ts?.('grad') });
      g.setPipeline(this.grad); g.setBindGroup(0, this.gradBG); g.dispatchWorkgroups(Math.ceil(nx / 32), Math.ceil(ny / 8), Math.ceil(nz / 4));
      g.end();
    } else enc.copyBufferToTexture({ buffer: this.VB, bytesPerRow: this.rowWords * 4, rowsPerImage: ny }, { texture: this.tex }, [nx, ny, nz]);
    if (this.brick) {
      const b = enc.beginComputePass({ timestampWrites: ts?.('bricks') });
      b.setPipeline(this.bricks); b.setBindGroup(0, this.bricksBG);
      b.dispatchWorkgroups(Math.ceil(this.bd[0] / 4), Math.ceil(this.bd[1] / 4), Math.ceil(this.bd[2] / 4));
      b.end();
    }
  }
  // Storage-buffer path (as render3d.js): RGBA8 pixels in this.out. volume: false reuses the last prepared volume
  // (camera-only change while phi is unchanged).
  encode(enc, { volume = true, ts } = {}) {
    if (volume) this.encodeVolume(enc, ts);
    const p = enc.beginComputePass({ timestampWrites: ts?.('march') });
    p.setPipeline(this.pipe); p.setBindGroup(0, this.bg); p.dispatchWorkgroups(Math.ceil(this.W / 8), Math.ceil(this.H / 8));
    p.end();
  }
  // Texture path: draws the same image into a color attachment of size width x height, e.g.
  // encodeTo(enc, context.getCurrentTexture().createView(), navigator.gpu.getPreferredCanvasFormat()).
  // The shader writes display-encoded (gamma 2.2) values, so use a non-sRGB format (rgba8unorm / bgra8unorm).
  encodeTo(enc, view, format = 'bgra8unorm', { volume = true, ts } = {}) {
    if (volume) this.encodeVolume(enc, ts);
    let r = this.rp.get(format);
    if (!r) {
      const module = this.device.createShaderModule({ code: marchCode(this.volume === 'r32float', this.filterable, 'fragment', this.acc) });
      const pipe = this.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
      const bg = this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.U } }, { binding: 1, resource: this.tex.createView() },
        { binding: 2, resource: this.sampler }, { binding: 4, resource: { buffer: this.BR } }] });
      this.rp.set(format, r = { pipe, bg });
    }
    const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], timestampWrites: ts?.('march') });
    p.setPipeline(r.pipe); p.setBindGroup(0, r.bg); p.draw(3);
    p.end();
  }
  // Storage-texture path: the compute march writes straight into an rgba8unorm texture view with STORAGE_BINDING
  // usage (e.g. a canvas configured with format 'rgba8unorm' and that usage). 'bgra8unorm' needs the
  // 'bgra8unorm-storage' device feature. Faster than encodeTo (compute instead of fragment shading).
  encodeToStorage(enc, view, format = 'rgba8unorm', { volume = true, ts } = {}) {
    if (volume) this.encodeVolume(enc, ts);
    let r = this.sp.get(format);
    if (!r) this.sp.set(format, r = { pipe: this.device.createComputePipeline({ layout: 'auto', compute: { module: this.device.createShaderModule({ code: marchCode(this.volume === 'r32float', this.filterable, format, this.acc) }), entryPoint: 'main' } }), bgs: new WeakMap() });
    let bg = r.bgs.get(view);
    if (!bg) r.bgs.set(view, bg = this._bg(r.pipe, [{ buffer: this.U }, this.tex.createView(), this.sampler, view, { buffer: this.BR }]));
    const p = enc.beginComputePass({ timestampWrites: ts?.('march') });
    p.setPipeline(r.pipe); p.setBindGroup(0, bg); p.dispatchWorkgroups(Math.ceil(this.W / 8), Math.ceil(this.H / 8));
    p.end();
  }
  async read() {
    const enc = this.device.createCommandEncoder();
    this.encode(enc);
    enc.copyBufferToBuffer(this.out, 0, this.rb, 0, this.W * this.H * 4);
    this.device.queue.submit([enc.finish()]);
    await this.rb.mapAsync(GPUMapMode.READ);
    const px = new Uint8Array(this.rb.getMappedRange().slice(0));
    this.rb.unmap();
    return px;
  }
}

// ---------------------------------------------------------------- volume prep shaders
const PREP_HEAD = `
struct P { nx: u32, ny: u32, nz: u32, rowWords: u32, bx: u32, by: u32, bz: u32, B: u32 };
@group(0) @binding(0) var<uniform> U: P;`;
// per-cell hash for the dither (unbiased rounding to 8 bits)
const HASH = `
fn hash4(x: vec4u, y: u32, z: u32) -> vec4u {
  var h = (x * 0x9E3779B1u) ^ vec4u(y * 0x85EBCA77u) ^ vec4u(z * 0xC2B2AE3Du);
  h ^= h >> vec4u(15u); h *= 0x2C1B3C6Du; h ^= h >> vec4u(12u); h *= 0x297A2D39u; h ^= h >> vec4u(15u);
  return h;
}`;

// Display blur + quantize. One round of the [1 2 1]/4 kernel along x, then y, then z with replicated edges, in the
// same order and with the same arithmetic as three separable passes, but in one pass: an invocation covers 4 cells in
// x, 4 rows in y and 8 layers in z and slides along z, keeping the last three xy-blurred layers (2.8 loads per cell
// instead of 13.5 for a plain 27-tap stencil; measured 0.28 ms vs 1.39 ms at 512x256x256).
// ref = false: bytes, floor(255 v + dither); exact 0 and 1 stay exact. ref = true: f32.
function packCode(ref, blur) {
  const store = ref
    ? `let q = bitcast<vec4u>(v); let o = (u32(zc) * U.ny + u32(yc)) * U.rowWords + u32(x0);
          V[o] = q.x; V[o + 1u] = q.y; V[o + 2u] = q.z; V[o + 3u] = q.w;`
    : `let r = vec4f(hash4(vec4u(u32(x0)) + vec4u(0u, 1u, 2u, 3u), u32(yc), u32(zc)) >> vec4u(8u)) / 16777216.0;
          let q = vec4u(min(floor(clamp(v, vec4f(0.0), vec4f(1.0)) * 255.0 + r), vec4f(255.0)));
          V[(u32(zc) * U.ny + u32(yc)) * U.rowWords + u32(x0 >> 2u)] = q.x | (q.y << 8u) | (q.z << 16u) | (q.w << 24u);`;
  const head = `${PREP_HEAD}${ref ? '' : HASH}
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<u32>;`;
  if (!blur) return `${head}
@compute @workgroup_size(4, 8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x * 4u >= U.nx || g.y >= U.ny || g.z >= U.nz) { return; }
  let x0 = i32(g.x * 4u); let yc = i32(g.y); let zc = i32(g.z);
  let b = (g.z * U.ny + g.y) * U.nx + g.x * 4u;
  let v = vec4f(A[b], A[b + 1u], A[b + 2u], A[b + 3u]);
  ${store}
}`;
  return `${head}
fn xrow(x0: i32, y: i32, z: i32) -> vec4f { // x-blurred values of cells x0..x0+3 in row (y, z)
  let b = (u32(clamp(z, 0, i32(U.nz) - 1)) * U.ny + u32(clamp(y, 0, i32(U.ny) - 1))) * U.nx;
  let i = b + u32(x0);
  let c = vec4f(A[i], A[i + 1u], A[i + 2u], A[i + 3u]);
  let m = vec4f(A[b + u32(max(x0 - 1, 0))], c.xyz);
  let p = vec4f(c.yzw, A[b + u32(min(x0 + 4, i32(U.nx) - 1))]);
  return 0.25 * m + 0.5 * c + 0.25 * p;
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let x0 = i32(g.x * 4u); let y0 = i32(g.y * 4u); let z0 = i32(g.z * 8u);
  if (x0 >= i32(U.nx) || y0 >= i32(U.ny) || z0 >= i32(U.nz)) { return; }
  var a: array<vec4f, 4>; var b: array<vec4f, 4>; var c: array<vec4f, 4>; // xy-blurred layers z-1, z, z+1
  for (var l = -1; l <= 8; l++) {
    let z = z0 + l;
    var r: array<vec4f, 6>;
    for (var j = 0; j < 6; j++) { r[j] = xrow(x0, y0 + j - 1, z); }
    for (var j = 0; j < 4; j++) { a[j] = b[j]; b[j] = c[j]; c[j] = 0.25 * r[j] + 0.5 * r[j + 1] + 0.25 * r[j + 2]; }
    let zc = z - 1;
    if (l >= 1 && zc < i32(U.nz)) {
      for (var j = 0; j < 4; j++) {
        let yc = y0 + j;
        if (yc < i32(U.ny)) {
          let v = 0.25 * a[j] + 0.5 * b[j] + 0.25 * c[j];
          ${store}
        }
      }
    }
  }
}`;
}

// rgba8 volume: a = phi byte, rgb = 128 + (B[i+2] - B[i-2]) / 2 per axis (replicated edges, as clamp-to-edge sampling
// at p +- 2 cells gives). The halving is dithered with one bit; a zero difference is stored as exactly 128.
function gradCode() {
  return `${PREP_HEAD}${HASH}
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var G: texture_storage_3d<rgba8unorm, write>;
fn word(x: i32, y: i32, z: i32) -> vec4i { // the 4 cells of word x in row (y, z), row index clamped
  let w = V[(u32(clamp(z, 0, i32(U.nz) - 1)) * U.ny + u32(clamp(y, 0, i32(U.ny) - 1))) * U.rowWords + u32(x)];
  return vec4i((vec4u(w) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u));
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x * 4u >= U.nx || g.y >= U.ny || g.z >= U.nz) { return; }
  let x = i32(g.x); let y = i32(g.y); let z = i32(g.z);
  let nw = i32(U.nx / 4u);
  let c = word(x, y, z);
  let l = word(max(x - 1, 0), y, z); let r = word(min(x + 1, nw - 1), y, z);
  var xm = vec4i(l.z, l.w, c.x, c.y); var xp = vec4i(c.z, c.w, r.x, r.y);
  if (x == 0) { xm = vec4i(c.x, c.x, c.x, c.y); }
  if (x == nw - 1) { xp = vec4i(c.z, c.w, c.w, c.w); }
  let dx = xp - xm;
  let dy = word(x, y + 2, z) - word(x, y - 2, z);
  let dz = word(x, y, z + 2) - word(x, y, z - 2);
  let h = hash4(vec4u(g.x * 4u) + vec4u(0u, 1u, 2u, 3u), g.y, g.z);
  let ex = clamp(128 + ((dx + vec4i((h >> vec4u(29u)) & vec4u(1u))) >> vec4u(1u)), vec4i(0), vec4i(255));
  let ey = clamp(128 + ((dy + vec4i((h >> vec4u(30u)) & vec4u(1u))) >> vec4u(1u)), vec4i(0), vec4i(255));
  let ez = clamp(128 + ((dz + vec4i(h >> vec4u(31u))) >> vec4u(1u)), vec4i(0), vec4i(255));
  for (var k = 0; k < 4; k++) {
    textureStore(G, vec3i(x * 4 + k, y, z), vec4f(f32(ex[k]), f32(ey[k]), f32(ez[k]), f32(c[k])) / 255.0);
  }
}`;
}

// Brick value = ceil(255 * max) of the stored volume over the brick's cells plus one cell on every side. A trilinear
// sample at any point of the brick (even half a cell outside) only touches those cells, so it cannot exceed the value.
function brickCode(ref) {
  const rowMax = ref
    ? `for (var x = x0; x <= x1; x++) { m = max(m, u32(ceil(clamp(bitcast<f32>(V[rb + x]), 0.0, 1.0) * 255.0))); }`
    : `let w0 = x0 >> 2u; let w1 = x1 >> 2u; // 4 cells per u32, cells outside [x0, x1] masked to 0
      for (var w = w0; w <= w1; w++) {
        var v = V[rb + w];
        if (w == w0) { v &= 0xffffffffu << (8u * (x0 & 3u)); }
        if (w == w1) { v &= 0xffffffffu >> (8u * (3u - (x1 & 3u))); }
        let b = (vec4u(v) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u);
        m = max(m, max(max(b.x, b.y), max(b.z, b.w)));
      }`;
  return `${PREP_HEAD}
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var<storage, read_write> BR: array<u32>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.bx || g.y >= U.by || g.z >= U.bz) { return; }
  let lo = vec3u(max(vec3i(g * U.B) - 1, vec3i(0)));
  let hi = min(g * U.B + U.B, vec3u(U.nx, U.ny, U.nz) - 1u);
  let x0 = lo.x; let x1 = hi.x;
  var m = 0u;
  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      let rb = (z * U.ny + y) * U.rowWords;
      ${rowMax}
    }
  }
  BR[(g.z * U.by + g.y) * U.bx + g.x] = m;
}`;
}

// separable f32 blur pass along one axis (as render3d.js); only used for the first smooth-1 rounds when smooth >= 2
function blurCode(axis) {
  const off = ['1u', 'U.nx', 'U.nx * U.ny'][axis], q = ['i % U.nx', '(i / U.nx) % U.ny', 'i / (U.nx * U.ny)'][axis], lim = ['U.nx', 'U.ny', 'U.nz'][axis];
  return `${PREP_HEAD}
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= U.nx * U.ny * U.nz) { return; }
  let c = ${q};
  let m = select(A[i], A[i - ${off}], c > 0u);
  let p = select(A[i], A[i + ${off}], c + 1u < ${lim});
  B[i] = 0.25 * m + 0.5 * A[i] + 0.25 * p;
}`;
}

// ---------------------------------------------------------------- ray march shader (compute or fragment entry)
function marchCode(ref, filterable, stage, acc) {
  // volAt: (gradient code, phi) of the rgba8 volume, or phi alone in the reference mode
  const samp = !ref ? `fn volAt(p: vec3f) -> vec4f { return textureSampleLevel(T, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), 0.0); }
fn phiAt(p: vec3f) -> f32 { return volAt(p).a; }` : filterable
    ? `fn phiAt(p: vec3f) -> f32 { return textureSampleLevel(T, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), 0.0).r; }
fn volAt(p: vec3f) -> vec4f { return vec4f(0.0, 0.0, 0.0, phiAt(p)); }`
    : `fn phiAt(p: vec3f) -> f32 { // manual trilinear (cell-centered)
  let d = vec3f(textureDimensions(T));
  let q = clamp(p / vec3f(U.eye.w, 1.0, U.fw.w) * d - 0.5, vec3f(0.0), d - 1.0);
  let i0 = vec3i(floor(q)); let fr = q - floor(q); let i1 = min(i0 + 1, vec3i(d) - 1);
  let a = mix(textureLoad(T, i0, 0).r, textureLoad(T, vec3i(i1.x, i0.y, i0.z), 0).r, fr.x);
  let b = mix(textureLoad(T, vec3i(i0.x, i1.y, i0.z), 0).r, textureLoad(T, vec3i(i1.x, i1.y, i0.z), 0).r, fr.x);
  let c = mix(textureLoad(T, vec3i(i0.x, i0.y, i1.z), 0).r, textureLoad(T, vec3i(i1.x, i0.y, i1.z), 0).r, fr.x);
  let e = mix(textureLoad(T, vec3i(i0.x, i1.y, i1.z), 0).r, textureLoad(T, i1, 0).r, fr.x);
  return mix(mix(a, b, fr.y), mix(c, e, fr.y), fr.z);
}
fn volAt(p: vec3f) -> vec4f { return vec4f(0.0, 0.0, 0.0, phiAt(p)); }`;
  // gradient of the display volume by central differences over +-NE cells
  const gradient = ref ? `let gr = vec3f(phiAt(p + vec3f(e, 0.0, 0.0)) - phiAt(p - vec3f(e, 0.0, 0.0)),
                             phiAt(p + vec3f(0.0, e, 0.0)) - phiAt(p - vec3f(0.0, e, 0.0)),
                             phiAt(p + vec3f(0.0, 0.0, e)) - phiAt(p - vec3f(0.0, 0.0, e))) / (2.0 * e);`
    : `var dl = vs.rgb * 2.0 - vec3f(256.0 / 255.0); // stored: 128 + 255 (phi(p + e) - phi(p - e)) / 2
              // Within half a cell of a domain face the texture coordinate is clamped, while in render3d.js the tap
              // pointing inwards keeps moving with p: take that axis from two samples (first samples of rays that
              // enter straight into material, e.g. the loaded top face).
              let lo = p < vec3f(0.5 * h); let hi = p > ext - vec3f(0.5 * h);
              if (lo.x || hi.x) { dl.x = phiAt(p + vec3f(e, 0.0, 0.0)) - phiAt(p - vec3f(e, 0.0, 0.0)); }
              if (lo.y || hi.y) { dl.y = phiAt(p + vec3f(0.0, e, 0.0)) - phiAt(p - vec3f(0.0, e, 0.0)); }
              if (lo.z || hi.z) { dl.z = phiAt(p + vec3f(0.0, 0.0, e)) - phiAt(p - vec3f(0.0, 0.0, e)); }
              let gr = dl / (2.0 * e);`;
  // composite the wall / arrows that lie before the next volume sample at tc (same order as render3d.js)
  const surf = tc => `{
    let tc = ${tc};
    if (!wallDone && tW < 1e8 && tW <= min(tc, tA)) {
      wallDone = true;
      let pw = o + tW * d;
      let hatch = fract((pw.x + pw.y + pw.z) * 22.0) < 0.18;
      let wc = select(vec3f(0.62, 0.56, 0.92), vec3f(0.38, 0.31, 0.84), hatch);
      let aw = select(0.55, 0.9, hatch);
      amb += Tr * aw * wc; Tr *= 1.0 - aw;
    }
    if (!arrowDone && tA < 1e8 && tA <= tc) {
      arrowDone = true;
      let na = arrowNormal(o + tA * d);
      let red = vec3f(0.89, 0.29, 0.28);
      amb += Tr * red * (0.45 + 0.55 * max(dot(na, L), 0.0) + 0.25 * pow(max(dot(reflect(-L, na), -d), 0.0), 24.0));
      Tr = 0.0;
    }
  }`;
  // 3D DDA over the brick grid: step to the neighbouring brick across the nearest face
  const advance = `if (tM.x <= tM.y && tM.x <= tM.z) { cell.x += stp.x; tM.x += tDel.x; }
      else if (tM.y <= tM.z) { cell.y += stp.y; tM.y += tDel.y; }
      else { cell.z += stp.z; tM.z += tDel.z; }
      if (any(cell < vec3i(0)) || any(cell >= bd)) { cell = clamp(cell, vec3i(0), bd - vec3i(1)); tM = vec3f(1e30); }`;
  // stage: 'compute' (storage buffer) | 'fragment' (render pass) | a storage texture format (compute)
  const main = store => `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.img.x); let H = u32(U.img.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let g = pow(clamp(render(gid.xy), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));
  ${store}
}`;
  const entry = stage === 'compute' ? `
@group(0) @binding(3) var<storage, read_write> OUT: array<u32>;${main(`let u = vec3u(round(g * 255.0));
  OUT[gid.y * W + gid.x] = u.x | (u.y << 8u) | (u.z << 16u) | (255u << 24u);`)}` : stage !== 'fragment' ? `
@group(0) @binding(3) var OUT: texture_storage_2d<${stage}, write>;${main('textureStore(OUT, vec2i(gid.xy), vec4f(g, 1.0));')}` : `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return vec4f(pow(clamp(render(vec2u(pos.xy)), vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2)), 1.0);
}`;
  return `
const NE: f32 = 2.0;
struct Uni { eye: vec4f, fw: vec4f, rt: vec4f, up: vec4f, light: vec4f, load: vec4f, img: vec4f, load2: vec4f,
  slo: array<vec4f, 4>, shi: array<vec4f, 4>,
  skip: vec4f, // x: primary empty threshold on the brick value, y: shadow threshold, z: brick edge in cells
  alo: vec4f, ahi: vec4f, // bounding box of the load arrows
  bd: vec4f }; // brick grid size
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var T: texture_3d<f32>;
@group(0) @binding(2) var SM: sampler;
@group(0) @binding(4) var<storage, read> BR: array<u32>;
${samp}
fn sigma(phi: f32) -> f32 { return U.img.z * pow(clamp(phi, 0.0, 1.0), U.img.w) / U.light.w; } // per unit length
fn boxHit(o: vec3f, d: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
  let inv = 1.0 / d;
  let a = (lo - o) * inv; let b = (hi - o) * inv;
  let tmin = min(a, b); let tmax = max(a, b);
  return vec2f(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}
fn brickAt(c: vec3i, bd: vec3i) -> f32 { return f32(BR[u32((c.z * bd.y + c.y) * bd.x + c.x)] & 255u); }
// load arrows: a grid of downward arrows over the load patch
fn sdCyl(p: vec3f, r: f32, h0: f32, h1: f32) -> f32 {
  let d = vec2f(length(p.xz) - r, max(h0 - p.y, p.y - h1));
  return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}
fn sdCone(p: vec3f, r: f32, h: f32) -> f32 { // tip at origin pointing down, base at y = h
  let q = vec2f(length(p.xz), p.y);
  let k = vec2f(r, h);
  let t = clamp(dot(q, k) / dot(k, k), 0.0, 1.0);
  let c = q - k * t;
  let side = length(c) * select(1.0, -1.0, q.x * h < q.y * r && q.y < h);
  return max(side, max(-q.y, q.y - h));
}
fn sdArrows(p: vec3f) -> f32 {
  let c = U.load.xyz; let hw = max(U.load.w, 0.02); let hz = max(U.load2.x, 0.02); let nz = i32(U.load2.y);
  var d = 1e9;
  let nx = i32(U.load2.w);
  for (var i = 0; i < nx; i++) { for (var j = 0; j < nz; j++) {
    let xo = -hw + 2.0 * hw * f32(i) / f32(max(nx - 1, 1));
    let zo = -hz + 2.0 * hz * f32(j) / f32(max(nz - 1, 1));
    let q = p - (c + vec3f(xo, 0.0, zo));
    // both parts lie within radius 0.022 of the arrow axis, so their distance is >= length(q.xz) - 0.022:
    // an arrow failing this test cannot lower the minimum
    if (length(q.xz) - 0.0221 < d) { d = min(d, min(sdCone(q, 0.022, 0.05), sdCyl(q, 0.008, 0.045, 0.2))); }
  } }
  return d;
}
fn arrowNormal(p: vec3f) -> vec3f {
  let e = 0.001;
  return normalize(vec3f(sdArrows(p + vec3f(e, 0.0, 0.0)) - sdArrows(p - vec3f(e, 0.0, 0.0)),
                         sdArrows(p + vec3f(0.0, e, 0.0)) - sdArrows(p - vec3f(0.0, e, 0.0)),
                         sdArrows(p + vec3f(0.0, 0.0, e)) - sdArrows(p - vec3f(0.0, 0.0, e))));
}
// samples t = 2h + 1.5h * k (k < 400) as in render3d.js; bricks at or below the shadow threshold are stepped over
fn shadow(p: vec3f) -> f32 {
  let L = U.light.xyz;
  let bh = boxHit(p, L, vec3f(0.0), vec3f(U.eye.w, 1.0, U.fw.w));
  let h = U.light.w;
  let ds = 1.5 * h; let t0 = 2.0 * h;
  var tau = 0.0;
  if (bh.y < t0) { return 1.0; }
  let nS = i32(min(400.0, floor((bh.y - t0) / ds) + 1.0));
  let bs = U.skip.z * h;
  let bd = vec3i(U.bd.xyz);
  let dg = select(L, vec3f(1e-12), abs(L) < vec3f(1e-12));
  let inv = 1.0 / dg;
  let stp = vec3i(sign(dg));
  let tDel = abs(bs * inv);
  var cell = clamp(vec3i(floor(p / bs)), vec3i(0), bd - vec3i(1));
  var tM = ((vec3f(cell) + max(sign(dg), vec3f(0.0))) * bs - p) * inv;
  var k = 0;
  // one loop for brick steps and samples (kE: first lattice sample beyond the current brick)
  var kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / ds)));
  if (kE > 0 && !(brickAt(cell, bd) > U.skip.y)) { k = kE; }
  for (var it = 0; it < 100000; it++) {
    if (k >= kE) {
      if (k >= nS) { break; }
      ${advance}
      kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / ds)));
      if (kE > k && !(brickAt(cell, bd) > U.skip.y)) { k = kE; }
      continue;
    }
    tau += sigma(phiAt(p + (t0 + f32(k) * ds) * L)) * 1.5 * h;
    if (tau > 6.0) { break; }
    k++;
  }
  return exp(-tau);
}
fn render(pix: vec2u) -> vec3f {
  let W = u32(U.img.x); let H = u32(U.img.y);
  let uv = vec2f((f32(pix.x) + 0.5) / f32(W) * 2.0 - 1.0, 1.0 - (f32(pix.y) + 0.5) / f32(H) * 2.0);
  let o = U.eye.xyz;
  let d = normalize(U.fw.xyz + uv.x * U.rt.w * U.rt.xyz + uv.y * U.up.w * U.up.xyz);
  let L = U.light.xyz;
  let ext = vec3f(U.eye.w, 1.0, U.fw.w);
  // background: soft vertical gradient (linear space)
  let bg = mix(vec3f(0.80, 0.81, 0.83), vec3f(0.97, 0.97, 0.96), clamp(uv.y * 0.5 + 0.6, 0.0, 1.0));
  // arrows: sphere trace, only for rays that reach the arrows' bounding box
  var tA = 1e9;
  let ab = boxHit(o, d, U.alo.xyz, U.ahi.xyz);
  if (ab.y >= ab.x) { var t = 0.0;
    for (var k = 0; k < 160; k++) { let dd = sdArrows(o + t * d); if (dd < 0.0005) { tA = t; break; } t += dd; if (t > 50.0) { break; } } }
  // supports (clamped regions), drawn as hatched violet slabs
  var tW = 1e9;
  for (var k = 0; k < i32(U.load2.z); k++) {
    let sh = boxHit(o, d, U.slo[k].xyz, U.shi[k].xyz);
    if (sh.y > sh.x && sh.x < tW) { tW = sh.x; }
  }
  let bh = boxHit(o, d, vec3f(0.0), ext);
  let h = U.light.w;
  let dt = 0.3 * h;
  var Tr = 1.0;
  var amb = vec3f(0.0); var dif = vec3f(0.0); // split so the shadow can scale the direct part
  var pS = vec3f(-1.0); var haveS = false;
  let albedo = vec3f(0.62, 0.64, 0.68);
  var wallDone = false; var arrowDone = false;
  // per-pixel jitter of the first sample turns step aliasing (wood-grain bands) into fine noise
  let hs = fract(sin(dot(vec2f(pix), vec2f(12.9898, 78.233))) * 43758.5453);
  // volume samples at t0 + k * dt, k < nS (the lattice of render3d.js)
  let t0 = bh.x + hs * dt;
  let tEnd = select(bh.x, bh.y, bh.y > bh.x);
  var nS = 0;
  if (tEnd > t0) { nS = ${acc ? '1 << 30' : 'i32(ceil((tEnd - t0) / dt))'}; }
  var k = 0; var done = false;${acc ? ' var tAcc = t0;' : ''}
  if (nS > 0) {
    let bs = U.skip.z * h;
    let bd = vec3i(U.bd.xyz);
    let dg = select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
    let inv = 1.0 / dg;
    let stp = vec3i(sign(dg));
    let tDel = abs(bs * inv);
    var cell = clamp(vec3i(floor((o + bh.x * d) / bs)), vec3i(0), bd - vec3i(1));
    var tM = ((vec3f(cell) + max(sign(dg), vec3f(0.0))) * bs - o) * inv;
    // one loop for brick steps and samples (kE: first lattice sample beyond the current brick)
    var kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / dt)));
    if (kE > 0 && !(brickAt(cell, bd) > U.skip.x)) { k = kE; }
    for (var it = 0; it < 100000; it++) {
      if (k >= kE) {
        if (k >= nS) { break; }
        ${advance}
        kE = i32(min(f32(nS), ceil((min(tM.x, min(tM.y, tM.z)) - t0) / dt)));
        if (kE > k && !(brickAt(cell, bd) > U.skip.x)) { k = kE; } // empty brick: step over its samples
        continue;
      }
      ${acc ? 'if (tAcc >= tEnd) { break; }\n      let t = tAcc;' : 'let t = t0 + f32(k) * dt;'}
      ${surf('t')}
      if (Tr < 0.004) { done = true; break; }
      let p = o + t * d;
      let vs = volAt(p);
      let sg = sigma(vs.a);
      if (sg * dt > 1e-4) {
        let a = 1.0 - exp(-sg * dt);
        // gradient normal (outward = towards lower phi)
        let e = NE * h;
        ${gradient}
        let gl = length(gr);
        let wN = clamp(gl * h * 6.0, 0.0, 1.0); // how much a surface this sample is
        let n = -gr / max(gl, 1e-6);
        let lam = mix(0.6, max(dot(n, L), 0.0), wN);
        let spec = wN * 0.18 * pow(max(dot(reflect(-L, n), -d), 0.0), 20.0);
        let sky = mix(0.55, 0.5 + 0.5 * n.y, wN);
        amb += Tr * a * albedo * (0.38 * sky);
        dif += Tr * a * (albedo * 0.85 * lam + vec3f(spec));
        Tr *= 1.0 - a;
        if (!haveS && Tr < 0.5) { haveS = true; pS = p; }
        if (Tr < 0.004) { // surfaces before the next lattice sample, then stop (as the original loop does)
          ${surf(acc ? 'select(1e9, tAcc + dt, tAcc + dt < tEnd)' : 'select(1e9, t0 + f32(k + 1) * dt, k + 1 < nS)')}
          done = true; break;
        }
      }
      k++;${acc ? ' tAcc += dt;' : ''}
    }
  }
  if (!done) ${surf('1e9')}
  var sh = 1.0;
  if (haveS) { sh = 0.25 + 0.75 * shadow(pS); }
  return amb + sh * dif + Tr * bg;
}
${entry}`;
}
