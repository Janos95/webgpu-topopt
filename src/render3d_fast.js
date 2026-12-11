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
// 0.02-0.05 of an 8-bit level on average. (All of the above describes look: 'classic'.)
//
// look: 'studio' (default) renders the same volume with the same opacity model as a studio shot of a cast or printed
// part: soft key shadow, ambient occlusion, GGX material, floor, AgX tone mapping. See the comment at 'studio look'
// below for how, and scratch/fable/render3d_look for images and timings (about +0.15 ms per frame over the classic
// look at 512x256x256 and 1280x720 through encodeTo). It adds 24 MB of textures at 512x256x256 (transmittance pyramid
// 19 MB, smooth-normal texture 5 MB) plus one rgba8 image for encodeTo.

export class VolumeRendererFast {
  // volume: 'rgba8' (default) | 'r32float' (reference precision: float volume, gradient from 6 extra samples as in
  //         render3d.js; slow, for image comparisons; classic look only)
  // brick: brick edge in cells for empty-space skipping (multiple of 4; 0 = no skipping)
  // accumulateT: verification only (needs brick: 0): step t by repeated t += dt like render3d.js instead of
  //         t0 + k * dt, which reproduces its float rounding of the sample positions bit for bit
  // look: 'studio' (default with the rgba8 volume) | 'classic' (the shading of render3d.js)
  // studio: overrides of STUDIO_DEFAULTS (features, material, lights; see there)
  // present: how encodeTo draws the studio look: 'blit' (default: compute march into an internal texture, then a
  //         copy pass) | 'fragment' (march in the fragment shader, as the classic look does)
  constructor(device, solver, { width = 1280, height = 720, smooth = 1, volume = 'rgba8', brick = 8, accumulateT = false, look, studio = {}, present = 'blit' } = {}) {
    this.device = device; this.s = solver; this.W = width; this.H = height; this.smooth = smooth; this.volume = volume; this.brick = brick;
    const { nelx: nx, nely: ny, nelz: nz } = solver;
    if (volume !== 'rgba8' && volume !== 'r32float') throw new Error(`unknown volume mode ${volume}`);
    if (nx % 4) throw new Error('nelx must be a multiple of 4');
    if (brick % 4) throw new Error('brick must be a multiple of 4 (or 0)');
    if (accumulateT && brick) throw new Error('accumulateT needs brick: 0');
    this.acc = accumulateT;
    const ref = volume === 'r32float';
    this.look = look ?? (ref || accumulateT ? 'classic' : 'studio');
    if (this.look !== 'studio' && this.look !== 'classic') throw new Error(`unknown look ${this.look}`);
    const st = this.look === 'studio';
    if (st && (ref || accumulateT)) throw new Error("look: 'studio' needs the rgba8 volume");
    if (st) {
      const F = this.F = { ...STUDIO_DEFAULTS, ...studio };
      F.mat = { ...MATERIALS.resin, ...(typeof F.material === 'string' ? MATERIALS[F.material] : F.material) };
      if (!F.mat || (typeof F.material === 'string' && !MATERIALS[F.material])) throw new Error(`unknown material ${F.material}`);
      this.present = present;
    }
    this.filterable = !ref || device.features.has('float32-filterable');
    const N = nx * ny * nz, S = GPUBufferUsage.STORAGE, U = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, TU = GPUTextureUsage;
    // VB: display volume in row layout. rgba8: one byte per cell (4 cells per u32). r32float: f32 per cell, rows padded
    // to 256 bytes for the buffer->texture copy.
    this.rowWords = ref ? Math.ceil(nx / 64) * 64 : nx / 4;
    this.VB = device.createBuffer({ size: this.rowWords * 4 * ny * nz, usage: S | GPUBufferUsage.COPY_SRC });
    this.tex = device.createTexture({ size: [nx, ny, nz], dimension: '3d', format: ref ? 'r32float' : 'rgba8unorm', usage: TU.TEXTURE_BINDING | (ref ? TU.COPY_DST : TU.STORAGE_BINDING) });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge' });
    this.out = device.createBuffer({ size: width * height * 4, usage: S | GPUBufferUsage.COPY_SRC });
    this.rb = device.createBuffer({ size: width * height * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.U = device.createBuffer({ size: 576, usage: U });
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
      this.grad = cp(gradCode(st)); // studio: the outside of the domain counts as empty, so cut faces get normals
      this.gradBG = bg(this.grad, [{ buffer: this.PU }, { buffer: this.VB }, this.tex.createView()]);
    }
    if (brick) {
      this.bricks = cp(brickCode(ref));
      this.bricksBG = bg(this.bricks, [{ buffer: this.PU }, { buffer: this.VB }, { buffer: this.BR }]);
    }
    this.usesOC = st && (this.F.shadows || this.F.ao > 0);
    this.usesNT = st && this.F.smoothNormals;
    if (this.usesOC || this.usesNT) {
      // transmittance pyramid for the cone-traced shadow and ambient light: level 0 has 2-cell voxels
      const od = [nx / 2, Math.ceil(ny / 2), Math.ceil(nz / 2)];
      const levels = Math.max(2, Math.min(7, Math.floor(Math.log2(Math.min(...od)))));
      const dimAt = l => od.map(v => Math.max(1, Math.ceil(v / 2 ** l)));
      this.occ = device.createTexture({ size: od, dimension: '3d', format: 'rgba8unorm', mipLevelCount: levels, usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING });
      this.OU = device.createBuffer({ size: 16, usage: U });
      const lv = l => this.occ.createView({ baseMipLevel: l, mipLevelCount: 1 });
      this.occ0 = cp(occ0Code());
      this.occ0BG = bg(this.occ0, [{ buffer: this.PU }, { buffer: this.VB }, lv(0), { buffer: this.OU }]);
      this.occ0Groups = [Math.ceil(nx / 32), Math.ceil(od[1] / 8), Math.ceil(od[2] / 4)];
      this.occN = cp(occNCode());
      this.occNBG = []; this.occNGroups = [];
      for (let l = 1; l < levels; l++) {
        this.occNBG.push(bg(this.occN, [lv(l - 1), lv(l)]));
        this.occNGroups.push(dimAt(l).map(v => Math.ceil(v / 4)));
      }
      if (this.usesNT) {
        // smooth normals: gradient of the mean phi of 4-cell (and coarser) voxels, from the pyramid's alpha channel
        const nl = Math.min(3, levels - 1);
        this.ntex = device.createTexture({ size: dimAt(1), dimension: '3d', format: 'rgba16float', mipLevelCount: nl, usage: TU.TEXTURE_BINDING | TU.STORAGE_BINDING });
        this.nt = cp(ntCode());
        this.ntBG = []; this.ntGroups = [];
        for (let j = 0; j < nl; j++) {
          this.ntBG.push(bg(this.nt, [lv(j + 1), this.ntex.createView({ baseMipLevel: j, mipLevelCount: 1 })]));
          this.ntGroups.push(dimAt(j + 1).map(v => Math.ceil(v / 4)));
        }
      }
    }
    this.pipe = cp(st ? studioCode('compute', this.F) : marchCode(ref, this.filterable, 'compute', this.acc));
    this.bg = this._marchBG(this.pipe, { buffer: this.out });
    this.rp = new Map(); // render pipelines by target format (encodeTo)
    this.sp = new Map(); // compute pipelines by storage texture format (encodeToStorage)
  }
  // bind group of a march pipeline (out: the storage buffer or storage texture view at binding 3; none for a fragment shader)
  _marchBG(pipe, out) {
    const e = [{ binding: 0, resource: { buffer: this.U } }, { binding: 1, resource: this.tex.createView() }, { binding: 2, resource: this.sampler }, { binding: 4, resource: { buffer: this.BR } }];
    if (out) e.push({ binding: 3, resource: out });
    if (this.usesOC) e.push({ binding: 5, resource: this.occ.createView() });
    if (this.usesNT) e.push({ binding: 6, resource: this.ntex.createView() });
    return this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: e });
  }
  // cam: {az, el (radians), dist, fov (deg), target [x,y,z], sigma, power} in domain units (height = 1); load: {cx, cy, cz, w, wz, F}
  // supports: [{rect: [x0,y0,z0,x1,y1,z1]}] normalized (up to 4), drawn as hatched violet slabs
  // extra: optional { clearBox: { enabled, cx, cy, cz, sx, sy, sz, min, max, highlight } } in domain units
  setView(cam, load, supports = [{ rect: [0, 0, 0, 0, 1, 1] }], extra = null) {
    const s = this.s, Lx = s.nelx / s.nely, Lz = s.nelz / s.nely;
    const tgt = cam.target || [Lx / 2, 0.45, Lz / 2];
    const eye = [tgt[0] + cam.dist * Math.cos(cam.el) * Math.sin(cam.az), tgt[1] + cam.dist * Math.sin(cam.el), tgt[2] + cam.dist * Math.cos(cam.el) * Math.cos(cam.az)];
    const sub = (a, b) => a.map((v, i) => v - b[i]), nrm = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const fw = nrm(sub(tgt, eye)), rt = nrm(cross(fw, [0, 1, 0])), up = cross(rt, fw);
    const t = Math.tan((cam.fov || 30) * Math.PI / 360);
    const light = nrm([-0.45, 1.0, 0.65]);
    const sigma = cam.sigma ?? 12, power = cam.power ?? 8;
    const f = new Float32Array(144);
    f.set([...eye, Lx], 0); f.set([...fw, Lz], 4); f.set([...rt, t * this.W / this.H], 8); f.set([...up, t], 12);
    f.set([...light, 1 / s.nely], 16);
    const showArrows = !!(load && load.arrows !== false && load.mode !== 'ribbon');
    const hx = showArrows ? load.w * Lx / 2 : 0;
    const hz = showArrows ? (load.wz !== undefined ? load.wz * Lz / 2 : hx) : 0;
    if (showArrows) f.set([load.cx * Lx, load.cy, load.cz * Lz, hx], 20);
    f.set([this.W, this.H, sigma, power], 24);
    const sup = supports.slice(0, 6);
    const na = hh => Math.max(3, Math.min(5, Math.round(2 * hh / 0.3) + 1)); // arrows per axis
    f.set([hz, na(hz), sup.length, na(hx)], 28);
    const pad = 0.006;
    sup.forEach((sp, k) => {
      const [x0, y0, z0, x1, y1, z1] = sp.rect;
      f.set([x0 * Lx - pad, y0 - pad, z0 * Lz - pad, 0], 32 + 4 * k);
      f.set([x1 * Lx + pad, y1 + pad, z1 * Lz + pad, 0], 56 + 4 * k);
    });
    // Empty-brick thresholds on the brick value m = ceil(255 * max). Half a level of margin covers filter rounding.
    //  primary: the marcher ignores a sample when sigma(phi) * dt <= 1e-4 (dt = 0.3 cells), i.e. phi <= (1e-4 / (0.3 A))^(1/p)
    //  shadow: 400 steps of 1.5 cells through phi <= phiS add at most 0.002 of optical depth
    const thr = x => Math.floor(255 * x - 0.5);
    f.set([thr((1e-4 / (0.3 * sigma)) ** (1 / power)), thr((0.002 / (600 * sigma)) ** (1 / power)), this.brick || 1e9, 0], 80);
    // bounding box of the load arrows (cone radius 0.022, height 0.2 above the load point); alo.w > 0.5 enables arrows
    if (showArrows) {
      const ax = Math.max(hx, 0.02) + 0.024, az = Math.max(hz, 0.02) + 0.024;
      f.set([load.cx * Lx - ax, load.cy - 0.002, load.cz * Lz - az, 1], 84);
      f.set([load.cx * Lx + ax, load.cy + 0.202, load.cz * Lz + az, 0], 88);
    } else {
      f.set([0, 0, 0, 0], 84);
      f.set([0, 0, 0, 0], 88);
    }
    f.set([...this.bd, 0], 92);
    if (this.look === 'studio') {
      const F = this.F, m = F.mat, L3 = nrm(F.light), v3 = x => typeof x === 'number' ? [x, x, x] : x;
      f.set([...L3, 1 / s.nely], 16);
      // the primary ray ignores a sample when its optical depth over one step is <= 1e-4
      f[80] = thr((1e-4 / (F.step * sigma)) ** (1 / power));
      const key = F.keyColor.map(v => v * F.key), sky = v3(F.sky), hor = v3(F.horizon), floor = v3(F.floor);
      f.set([...key, F.softness], 96);
      f.set([...sky, F.aoRange], 100);
      f.set([...hor, F.groundY], 104);
      f.set([...floor, F.pool], 108);
      f.set([...v3(m.albedo), m.rough], 112);
      f.set([...v3(m.f0), m.metal], 116);
      f.set([cam.exposure ?? F.exposure, F.vignette, F.contrast, F.saturation], 120);
      f.set([F.far, F.bias, F.groundAoRange, F.rim], 124);
      f.set([F.normalLod, 0, 0, 0], 132);
      // radiance of the unshadowed floor: albedo * (key * cos + sky light from above)
      f.set([...floor.map((a, i) => a * (key[i] * L3[1] + 0.5 * (sky[i] + hor[i]))), F.bounce], 128);
      if (this.occ && this._occKey !== `${sigma}|${power}`) { // the pyramid stores exp(-sigma phi^power) products
        this._occKey = `${sigma}|${power}`; this._occDirty = true;
        this.device.queue.writeBuffer(this.OU, 0, new Float32Array([sigma, power, 0, 0]));
      }
    }
    const cb = extra?.clearBox;
    if (cb && cb.enabled !== false) {
      const lo = cb.min || [cb.cx - cb.sx / 2, cb.cy - cb.sy / 2, cb.cz - cb.sz / 2];
      const hi = cb.max || [cb.cx + cb.sx / 2, cb.cy + cb.sy / 2, cb.cz + cb.sz / 2];
      f.set([lo[0], lo[1], lo[2], 1], 136);
      f.set([hi[0], hi[1], hi[2], cb.highlight ? 1 : 0], 140);
    }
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
    if (this.occ) this.encodeOcc(enc, ts);
  }
  // Transmittance pyramid of the studio look (from the display volume VB of the last encodeVolume): level 0 from the
  // cell bytes, every further level from the one below. Runs with the volume prep, or alone after sigma/power changed.
  encodeOcc(enc, ts) {
    const p = enc.beginComputePass({ timestampWrites: ts?.('occ') });
    p.setPipeline(this.occ0); p.setBindGroup(0, this.occ0BG); p.dispatchWorkgroups(...this.occ0Groups);
    p.setPipeline(this.occN);
    this.occNBG.forEach((b, i) => { p.setBindGroup(0, b); p.dispatchWorkgroups(...this.occNGroups[i]); });
    if (this.usesNT) {
      p.setPipeline(this.nt);
      this.ntBG.forEach((b, i) => { p.setBindGroup(0, b); p.dispatchWorkgroups(...this.ntGroups[i]); });
    }
    p.end();
    this._occDirty = false;
  }
  _prep(enc, volume, ts) {
    if (volume) this.encodeVolume(enc, ts);
    else if (this.occ && this._occDirty) this.encodeOcc(enc, ts);
  }
  // Storage-buffer path (as render3d.js): RGBA8 pixels in this.out. volume: false reuses the last prepared volume
  // (camera-only change while phi is unchanged).
  encode(enc, { volume = true, ts } = {}) {
    this._prep(enc, volume, ts);
    const p = enc.beginComputePass({ timestampWrites: ts?.('march') });
    p.setPipeline(this.pipe); p.setBindGroup(0, this.bg); p.dispatchWorkgroups(Math.ceil(this.W / 8), Math.ceil(this.H / 8));
    p.end();
  }
  // Texture path: draws the same image into a color attachment of size width x height, e.g.
  // encodeTo(enc, context.getCurrentTexture().createView(), navigator.gpu.getPreferredCanvasFormat()).
  // The shader writes display-encoded values, so use a non-sRGB format (rgba8unorm / bgra8unorm).
  // Studio look with present: 'blit': the march runs as a compute pass into an internal rgba8unorm texture (faster
  // than marching in a fragment shader), and a second pass copies that texture to the attachment.
  encodeTo(enc, view, format = 'bgra8unorm', { volume = true, ts } = {}) {
    this._prep(enc, volume, ts);
    const st = this.look === 'studio', blit = st && this.present === 'blit';
    let r = this.rp.get(format);
    if (!r) {
      const code = blit ? BLIT : st ? studioCode('fragment', this.F) : marchCode(this.volume === 'r32float', this.filterable, 'fragment', this.acc);
      const module = this.device.createShaderModule({ code });
      const pipe = this.device.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] }, primitive: { topology: 'triangle-list' } });
      if (blit && !this.itex) {
        this.itex = this.device.createTexture({ size: [this.W, this.H], format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
        this.iview = this.itex.createView();
      }
      const bg = blit ? this.device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: this.iview }] }) : this._marchBG(pipe, null);
      this.rp.set(format, r = { pipe, bg });
    }
    if (blit) this.encodeToStorage(enc, this.iview, 'rgba8unorm', { volume: false, ts });
    const p = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], timestampWrites: ts?.(blit ? 'blit' : 'march') });
    p.setPipeline(r.pipe); p.setBindGroup(0, r.bg); p.draw(3);
    p.end();
  }
  // Storage-texture path: the compute march writes straight into an rgba8unorm texture view with STORAGE_BINDING
  // usage (e.g. a canvas configured with format 'rgba8unorm' and that usage). 'bgra8unorm' needs the
  // 'bgra8unorm-storage' device feature. Faster than a fragment-shader march (compute instead of fragment shading).
  encodeToStorage(enc, view, format = 'rgba8unorm', { volume = true, ts } = {}) {
    this._prep(enc, volume, ts);
    let r = this.sp.get(format);
    if (!r) {
      const code = this.look === 'studio' ? studioCode(format, this.F) : marchCode(this.volume === 'r32float', this.filterable, format, this.acc);
      this.sp.set(format, r = { pipe: this.device.createComputePipeline({ layout: 'auto', compute: { module: this.device.createShaderModule({ code }), entryPoint: 'main' } }), bgs: new WeakMap() });
    }
    let bg = r.bgs.get(view);
    if (!bg) r.bgs.set(view, bg = this._marchBG(r.pipe, view));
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
// pad0 (studio look): cells outside the domain count as empty instead of replicating the edge, so material that is cut
// by a domain face gets a gradient (a normal) there.
function gradCode(pad0 = false) {
  return `${PREP_HEAD}${HASH}
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var G: texture_storage_3d<rgba8unorm, write>;
fn word(x: i32, y: i32, z: i32) -> vec4i { // the 4 cells of word x in row (y, z), row index clamped
  ${pad0 ? 'if (y < 0 || y >= i32(U.ny) || z < 0 || z >= i32(U.nz)) { return vec4i(0); }' : ''}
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
  if (x == 0) { xm = ${pad0 ? 'vec4i(0, 0, c.x, c.y)' : 'vec4i(c.x, c.x, c.x, c.y)'}; }
  if (x == nw - 1) { xp = ${pad0 ? 'vec4i(c.z, c.w, 0, 0)' : 'vec4i(c.z, c.w, c.w, c.w)'}; }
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

// load arrows (both looks)
const SDF = `// load arrows: a grid of downward arrows over the load patch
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
`;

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
  slo: array<vec4f, 6>, shi: array<vec4f, 6>,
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
${SDF}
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
  if (U.alo.w > 0.5 && ab.y >= ab.x) { var t = 0.0;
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

// ================================================================ studio look
// The same volume and the same opacity model (extinction sigma * phi^power per cell, display smoothing as before; gray
// phi stays semi-transparent haze) lit like a studio shot of a cast or printed part:
//  - key light with a soft shadow and sky light with ambient occlusion, both from cones traced through a
//    transmittance pyramid of the volume (built by small prep passes, see occ0Code). The cones start at one point
//    per pixel, the opacity-weighted mean depth along the ray, and scale the light collected along the ray. Haze
//    shadows and occludes in proportion to its density, like everything else;
//  - GGX specular + diffuse material, a procedural environment (sky gradient, overhead softbox, rim light, floor
//    bounce) for the ambient light and the reflections;
//  - a floor that receives the shadow and contact occlusion and runs into the backdrop without a horizon line;
//  - the opacity is integrated between samples (phi linear along a step), so there is no step banding and the
//    per-pixel jitter (noise) of the classic look is not needed;
//  - shading normals from 4-cell voxel means where the surface is broad (no voxel terraces, see surfAt), and normals
//    on material that is cut by a domain face (the outside counts as empty in the gradient);
//  - AgX tone mapping, a slight vignette, dithering of the 8-bit output, antialiased arrow edges and support hatching.
// Nothing here changes which phi is shown: no thresholding, cleanup or temporal blending.
export const MATERIALS = {
  resin: { albedo: [0.46, 0.47, 0.49], f0: 0.05, rough: 0.33, metal: 0 },   // satin gray resin / primer (default)
  clay: { albedo: [0.62, 0.61, 0.59], f0: 0.04, rough: 0.55, metal: 0 },    // matte light clay
  ceramic: { albedo: [0.82, 0.81, 0.78], f0: 0.06, rough: 0.2, metal: 0 },  // glazed white
  metal: { albedo: [0.7, 0.7, 0.7], f0: [0.86, 0.87, 0.89], rough: 0.4, metal: 1 }, // satin aluminium
};
export const STUDIO_DEFAULTS = {
  shadows: true,        // soft shadow of the key light (one cone per pixel)
  ao: 4,                // cones of the ambient gather: 0 (no occlusion), 1, 3, 4 or 6
  ground: true,         // floor with shadow and contact occlusion
  tone: 'agx',          // 'agx' | 'none' (clamp + gamma 2.2)
  dither: true,
  preint: true,         // integrate the opacity between samples; false: point samples as in the classic look
  jitter: false,        // per-pixel offset of the first sample (only useful with preint: false)
  step: 0.3,            // ray step in cells
  material: 'resin',    // name in MATERIALS or { albedo, f0, rough, metal }
  light: [-0.45, 1.0, 0.65], // direction to the key light
  key: 1.75, keyColor: [1.0, 0.97, 0.92], softness: 0.07, // radiance scale, tint, tan of the light's angular radius
  sky: [0.25, 0.27, 0.31], horizon: [0.11, 0.12, 0.14],   // ambient light: zenith and horizon radiance
  rim: 0.9,             // rim light (reflections only)
  // floor: reflectance scale (lit separately from the part, so it may exceed 1), height, radius of the light pool,
  // brightness far away relative to the pool, and how much of its light reaches the part from below
  floor: 1.75, groundY: -0.006, pool: 2.6, far: 0.82, bounce: 0.25,
  smoothNormals: true, normalLod: 0, normalLo: 0.15, normalHi: 0.5, // shading normals from 4-cell voxel means (see surfAt)
  aoRange: 0.6, groundAoRange: 0.9, bias: 2.0, // occlusion ranges (domain heights), start offset of the cones (cells)
  exposure: 1.0, vignette: 0.22, contrast: 1.22, saturation: 1.08, // AgX look: power on the encoded value, saturation
};
const CONES = { // local directions (z = normal), weights, tan of the half-angle
  1: { tan: 0.8, c: [[0, 0, 1, 1]] },
  3: { tan: 0.75, c: [[0, 0.766, 0.643, 1 / 3], [-0.663, -0.383, 0.643, 1 / 3], [0.663, -0.383, 0.643, 1 / 3]] },
  4: { tan: 0.6, c: [[0, 0, 1, 0.4], [0, 0.866, 0.5, 0.2], [-0.75, -0.433, 0.5, 0.2], [0.75, -0.433, 0.5, 0.2]] },
  6: { tan: 0.577, c: [[0, 0, 1, 0.25], ...[0, 1, 2, 3, 4].map(i => [0.866 * Math.cos(1.2566 * i), 0.866 * Math.sin(1.2566 * i), 0.5, 0.15])] },
};

// Transmittance pyramid. A voxel of level l covers (2^(l+1))^3 cells and stores, per axis, the fraction of light that
// crosses it along that axis: the product of the cell transmittances exp(-sigma phi^power) along the axis, averaged
// over the columns of the voxel. Averaging across and multiplying along keeps both limits right: uniform haze
// attenuates exponentially with the path length, and an opaque sheet that covers half of the voxel's cross-section
// blocks half of the light whatever its thickness. Values are dithered to 8 bits (unbiased for thin haze).
// The alpha channel holds the mean phi of the voxel (source of the smooth normals, see ntCode).
const HASH1 = `
fn hash3(x: u32, y: u32, z: u32) -> vec3f {
  var h = vec3u((x * 0x9E3779B1u) ^ (y * 0x85EBCA77u) ^ (z * 0xC2B2AE3Du)) + vec3u(0u, 0x68E31DA4u, 0xB5297A4Du);
  h ^= h >> vec3u(15u); h *= 0x2C1B3C6Du; h ^= h >> vec3u(12u); h *= 0x297A2D39u; h ^= h >> vec3u(15u);
  return vec3f(h >> vec3u(8u)) / 16777216.0;
}
fn q8(t: vec3f, r: vec3f) -> vec4f { return vec4f(min(floor(clamp(t, vec3f(0.0), vec3f(1.0)) * 255.0 + r), vec3f(255.0)) / 255.0, 1.0); }`;
function occ0Code() {
  return `${PREP_HEAD}${HASH1}
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var D: texture_storage_3d<rgba8unorm, write>;
struct O { sigma: f32, power: f32, a: f32, b: f32 };
@group(0) @binding(3) var<uniform> Q: O;
fn cells(x: u32, y: u32, z: u32) -> vec4f { // phi of the 4 cells of word x in row (y, z)
  let w = V[(min(z, U.nz - 1u) * U.ny + min(y, U.ny - 1u)) * U.rowWords + x];
  return vec4f((vec4u(w) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u)) / 255.0;
}
fn tr(ph: vec4f) -> vec4f { return exp(-Q.sigma * pow(ph, vec4f(Q.power))); } // transmittance of a cell
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3u) { // one word in x (two voxels), one voxel in y and z
  if (g.x * 4u >= U.nx || g.y * 2u >= U.ny || g.z * 2u >= U.nz) { return; }
  let pa = cells(g.x, 2u * g.y, 2u * g.z); let pb = cells(g.x, 2u * g.y + 1u, 2u * g.z);
  let pc = cells(g.x, 2u * g.y, 2u * g.z + 1u); let pe = cells(g.x, 2u * g.y + 1u, 2u * g.z + 1u);
  let a = tr(pa); let b = tr(pb); let c = tr(pc); let e = tr(pe);
  let tx = 0.25 * (a.xz * a.yw + b.xz * b.yw + c.xz * c.yw + e.xz * e.yw);
  let ab = a * b; let ce = c * e; let ty = 0.25 * (ab.xz + ab.yw + ce.xz + ce.yw);
  let ac = a * c; let be = b * e; let tz = 0.25 * (ac.xz + ac.yw + be.xz + be.yw);
  let ps = pa + pb + pc + pe; let mean = 0.125 * (ps.xz + ps.yw);
  for (var k = 0u; k < 2u; k++) {
    let x = 2u * g.x + k;
    textureStore(D, vec3i(vec3u(x, g.y, g.z)), vec4f(q8(vec3f(tx[k], ty[k], tz[k]), hash3(x, g.y, g.z)).rgb, mean[k]));
  }
}`;
}
function occNCode() {
  return `${HASH1}
@group(0) @binding(0) var S: texture_3d<f32>;
@group(0) @binding(1) var D: texture_storage_3d<rgba8unorm, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= textureDimensions(D))) { return; }
  let m = vec3i(textureDimensions(S)) - 1; let b = vec3i(g) * 2;
  let c000 = textureLoad(S, min(b, m), 0); let c100 = textureLoad(S, min(b + vec3i(1, 0, 0), m), 0);
  let c010 = textureLoad(S, min(b + vec3i(0, 1, 0), m), 0); let c110 = textureLoad(S, min(b + vec3i(1, 1, 0), m), 0);
  let c001 = textureLoad(S, min(b + vec3i(0, 0, 1), m), 0); let c101 = textureLoad(S, min(b + vec3i(1, 0, 1), m), 0);
  let c011 = textureLoad(S, min(b + vec3i(0, 1, 1), m), 0); let c111 = textureLoad(S, min(b + vec3i(1, 1, 1), m), 0);
  let t = 0.25 * vec3f(c000.x * c100.x + c010.x * c110.x + c001.x * c101.x + c011.x * c111.x,
                       c000.y * c010.y + c100.y * c110.y + c001.y * c011.y + c101.y * c111.y,
                       c000.z * c001.z + c100.z * c101.z + c010.z * c011.z + c110.z * c111.z);
  let mean = 0.125 * (c000.a + c100.a + c010.a + c110.a + c001.a + c101.a + c011.a + c111.a);
  textureStore(D, vec3i(g), vec4f(q8(t, hash3(g.x, g.y, g.z + 977u * u32(m.x))).rgb, mean));
}`;
}
// Smooth normals: Sobel gradient ([-1 0 1] along the axis, [1 2 1]/4 across) of the mean phi of the pyramid's voxels
// (alpha channel of level j + 1, voxels of 4 * 2^j cells), outside of the domain empty. The smoothing across removes
// the voxel-period ripple that a plain central difference shows on thin oblique plates. Stored as rgba16float.
function ntCode() {
  return `
@group(0) @binding(0) var S: texture_3d<f32>;
@group(0) @binding(1) var D: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let n = vec3i(textureDimensions(D));
  let c = vec3i(g);
  if (any(c >= n)) { return; }
  var v: array<f32, 27>;
  for (var k = 0; k < 27; k++) {
    let q = c + vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
    v[k] = 0.0;
    if (all(q >= vec3i(0)) && all(q < n)) { v[k] = textureLoad(S, q, 0).a; }
  }
  var gr = vec3f(0.0);
  for (var j = 0; j < 3; j++) { for (var i = 0; i < 3; i++) {
    let w = f32((2 - abs(i - 1)) * (2 - abs(j - 1))) / 16.0;
    gr += w * vec3f(v[2 + 3 * i + 9 * j] - v[3 * i + 9 * j], v[i + 6 + 9 * j] - v[i + 9 * j], v[i + 3 * j + 18] - v[i + 3 * j]);
  } }
  textureStore(D, c, vec4f(gr, v[13]));
}`;
}

// copy of the internal studio image to the color attachment (encodeTo with present: 'blit')
const BLIT = `
@group(0) @binding(0) var S: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return vec4f(textureLoad(S, vec2i(pos.xy), 0).rgb, 1.0); }`;

// stage: 'compute' (storage buffer) | 'fragment' (render pass) | a storage texture format (compute)
function studioCode(stage, F) {
  const usesOC = F.shadows || F.ao > 0;
  const cones = CONES[F.ao];
  if (F.ao && !cones) throw new Error('studio.ao must be 0, 1, 3, 4 or 6');
  const fl = x => Number.isInteger(x) ? x.toFixed(1) : String(x);
  // composite the supports / arrows / clearance box that lie before the next volume sample at tc
  const surf = tc => `{
    let tc = ${tc};
    if (!c0Done && tC0 < 1e8 && tC0 <= min(tc, min(tW, tA))) {
      c0Done = true;
      let cb = shadeClearBox(o + tC0 * d, tC0, pixA, false);
      cFlat += Tr * cb.a * cb.rgb; Tr *= 1.0 - cb.a;
    }
    if (!wallDone && tW < 1e8 && tW <= min(tc, tA)) {
      wallDone = true;
      let pw = o + tW * d;
      // hatched violet slab; the stripes are box-filtered over the pixel footprint
      let fwd = max(tW * pixA * 33.0, 1e-4);
      let hd = abs(fract((pw.x + pw.y + pw.z) * 22.0 - 0.09 + 0.5) - 0.5);
      let hatch = clamp((0.09 - hd) / fwd + 0.5, 0.0, 1.0);
      let wc = mix(vec3f(0.80, 0.70, 1.55), vec3f(0.34, 0.25, 1.0), hatch);
      let aw = mix(0.5, 0.9, hatch);
      cFlat += Tr * aw * wc; Tr *= 1.0 - aw;
    }
    if (!c0Done && tC0 < 1e8 && tC0 <= min(tc, tA)) {
      c0Done = true;
      let cb = shadeClearBox(o + tC0 * d, tC0, pixA, false);
      cFlat += Tr * cb.a * cb.rgb; Tr *= 1.0 - cb.a;
    }
    if (!arrowDone && tA < 1e8 && tA <= tc) {
      arrowDone = true;
      let pa = o + tA * d;
      let la = shade(arrowNormal(pa), 1.0, -d, pa.y, vec3f(0.80, 0.10, 0.08), vec3f(0.04), 0.4, 0.0);
      cFlat += Tr * aA * (la.amb + la.dir + la.env);
      Tr *= 1.0 - aA;
    }
    if (!c1Done && tC1 < 1e8 && tC1 <= tc) {
      c1Done = true;
      let cb = shadeClearBox(o + tC1 * d, tC1, pixA, true);
      cFlat += Tr * cb.a * cb.rgb; Tr *= 1.0 - cb.a;
    }
  }`;
  const advance = `if (tM.x <= tM.y && tM.x <= tM.z) { cell.x += stp.x; tM.x += tDel.x; }
      else if (tM.y <= tM.z) { cell.y += stp.y; tM.y += tDel.y; }
      else { cell.z += stp.z; tM.z += tDel.z; }
      if (any(cell < vec3i(0)) || any(cell >= bd)) { cell = clamp(cell, vec3i(0), bd - vec3i(1)); tM = vec3f(1e30); }`;
  const main = store => `
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let W = u32(U.img.x); let H = u32(U.img.y);
  if (gid.x >= W || gid.y >= H) { return; }
  let g = render(gid.xy);
  ${store}
}`;
  const entry = stage === 'compute' ? `
@group(0) @binding(3) var<storage, read_write> OUT: array<u32>;${main(`let u = vec3u(round(g * 255.0));
  OUT[gid.y * W + gid.x] = u.x | (u.y << 8u) | (u.z << 16u) | (255u << 24u);`)}` : stage !== 'fragment' ? `
@group(0) @binding(3) var OUT: texture_storage_2d<${stage}, write>;${main('textureStore(OUT, vec2i(gid.xy), vec4f(g, 1.0));')}` : `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(f32((i << 1u) & 2u) * 2.0 - 1.0, f32(i & 2u) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f { return vec4f(render(vec2u(pos.xy)), 1.0); }`;
  return `
const PI: f32 = 3.14159265;
const DT: f32 = ${fl(F.step)}; // ray step in cells
struct Uni { eye: vec4f, fw: vec4f, rt: vec4f, up: vec4f, light: vec4f, load: vec4f, img: vec4f, load2: vec4f,
  slo: array<vec4f, 6>, shi: array<vec4f, 6>,
  skip: vec4f, // x: primary empty threshold on the brick value, z: brick edge in cells
  alo: vec4f, ahi: vec4f, // bounding box of the load arrows
  bd: vec4f,   // brick grid size
  key: vec4f,  // rgb: key light (irradiance / pi), w: tan of its angular radius
  sky: vec4f,  // rgb: zenith radiance, w: range of the ambient occlusion
  hor: vec4f,  // rgb: horizon radiance, w: floor height
  gnd: vec4f,  // rgb: floor albedo, w: radius of the light pool on the floor
  alb: vec4f,  // rgb: albedo, w: roughness
  f0: vec4f,   // rgb: specular reflectance at normal incidence, w: metalness
  post: vec4f, // exposure, vignette, contrast, saturation
  misc: vec4f, // x: brightness of the far floor, y: start offset of the cones (cells), z: range of the floor occlusion, w: rim light
  c0: vec4f,   // rgb: radiance of the unshadowed floor, w: fraction of it that lights the part from below
  nrm: vec4f,  // x: level of NT for the smooth normals
  cblo: vec4f, // xyz: clearance box min, w: enabled
  cbhi: vec4f }; // xyz: clearance box max, w: highlight
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var T: texture_3d<f32>;
@group(0) @binding(2) var SM: sampler;
@group(0) @binding(4) var<storage, read> BR: array<u32>;
${usesOC ? '@group(0) @binding(5) var OC: texture_3d<f32>;' : ''}
${F.smoothNormals ? '@group(0) @binding(6) var NT: texture_3d<f32>;' : ''}
// Shading normal (xyz) and how much of a surface the point is (w; haze: 0) from the gradient gr of the display volume.
// The gradient over +-2 cells follows the voxel terraces of a surface that lies at a shallow angle to the grid, and
// its length changes quickly across the interface; the gradient of the 4-cell voxel means (NT) does neither. NT is
// used where it is strong (broad surfaces) and the fine gradient where NT cancels (features of a few cells).
fn surfAt(p: vec3f, gr: vec3f) -> vec4f {
  let gl = length(gr);
  let nf = -gr / max(gl, 1e-6);
  let wf = clamp(gl * U.light.w * 6.0, 0.0, 1.0);
  ${F.smoothNormals ? `let c = textureSampleLevel(NT, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), U.nrm.x).rgb;
  let l = length(c);
  let sc = smoothstep(${fl(F.normalLo)}, ${fl(F.normalHi)}, l) * smoothstep(0.02, 0.1, wf);
  let m = mix(nf, -c / max(l, 1e-5), sc);
  return vec4f(m / max(length(m), 1e-5), max(wf, sc));` : 'return vec4f(nf, wf);'}
}
fn volAt(p: vec3f) -> vec4f { return textureSampleLevel(T, SM, p / vec3f(U.eye.w, 1.0, U.fw.w), 0.0); }
fn boxHit(o: vec3f, d: vec3f, lo: vec3f, hi: vec3f) -> vec2f {
  let inv = 1.0 / d;
  let a = (lo - o) * inv; let b = (hi - o) * inv;
  let tmin = min(a, b); let tmax = max(a, b);
  return vec2f(max(max(tmin.x, tmin.y), max(tmin.z, 0.0)), min(min(tmax.x, tmax.y), tmax.z));
}
fn shadeClearBox(p: vec3f, t: f32, pixA: f32, back: bool) -> vec4f {
  let df = min(abs(p - U.cblo.xyz), abs(U.cbhi.xyz - p));
  let edgeDist = min(max(df.x, df.y), min(max(df.y, df.z), max(df.z, df.x)));
  let hl = U.cbhi.w;
  let ew = max(0.0045, t * pixA * mix(1.8, 2.5, hl));
  let edge = 1.0 - smoothstep(0.45 * ew, 1.45 * ew, edgeDist);
  let wireCol = mix(vec3f(0.92, 0.34, 0.06), vec3f(1.25, 0.55, 0.12), hl);
  let fillCol = vec3f(0.95, 0.52, 0.22);
  if (back) {
    return vec4f(wireCol, edge * mix(0.38, 0.58, hl));
  }
  let fillA = mix(0.07, 0.14, hl);
  let a = clamp(fillA + edge * (mix(0.86, 0.96, hl) - fillA), 0.0, 1.0);
  let col = mix(fillCol, wireCol, edge);
  return vec4f(col, a);
}
fn brickAt(c: vec3i, bd: vec3i) -> f32 { return f32(BR[u32((c.z * bd.y + c.y) * bd.x + c.x)] & 255u); }
${SDF}
fn hash12(p: vec2u, s: u32) -> f32 {
  var h = (p.x * 0x9E3779B1u) ^ (p.y * 0x85EBCA77u) ^ (s * 0xC2B2AE3Du);
  h ^= h >> 15u; h *= 0x2C1B3C6Du; h ^= h >> 12u; h *= 0x297A2D39u; h ^= h >> 15u;
  return f32(h >> 8u) / 16777216.0;
}
// ---- environment: sky gradient above, the lit floor below (darker right under the part)
fn ambUp() -> vec3f { return 0.5 * (U.sky.rgb + U.hor.rgb); }
fn floorGlow(y: f32) -> vec3f { let q = max(y - U.hor.w, 0.0); return U.c0.rgb * (U.c0.w * q / (q + 0.12)); }
fn envD(d: vec3f, y: f32) -> vec3f { // low-frequency radiance for the ambient gather
  return mix(floorGlow(y), mix(U.hor.rgb, U.sky.rgb, clamp(d.y, 0.0, 1.0)), smoothstep(-0.25, 0.25, d.y));
}
fn envS(r: vec3f, rough: f32, y: f32) -> vec3f { // radiance for reflections, blurred by the roughness
  let s = 0.06 + 0.5 * rough;
  var e = mix(floorGlow(y), mix(U.hor.rgb, U.sky.rgb, clamp(r.y, 0.0, 1.0)), smoothstep(-s, s, r.y));
  e += U.sky.rgb * smoothstep(0.80 - s, 0.90 + 0.3 * s, r.y); // overhead softbox
  e += vec3f(U.misc.w) * smoothstep(0.86 - s, 0.98, dot(r, vec3f(-0.597, 0.398, -0.696))); // rim light behind the part
  return e;
}
// light leaving a surface (or haze, wN -> 0) element before shadow and occlusion: sky part, key part, reflections
struct Lit { amb: vec3f, dir: vec3f, env: vec3f };
fn shade(n: vec3f, wN: f32, v: vec3f, y: f32, alb: vec3f, f0: vec3f, rough: f32, metal: f32) -> Lit {
  let L = U.light.xyz;
  let nl = max(dot(n, L), 0.0); let nv = max(dot(n, v), 0.02);
  let hv = normalize(L + v);
  let nh = max(dot(n, hv), 0.0); let vh = max(dot(v, hv), 0.0);
  let a = clamp(rough * rough + 0.5 * U.key.w, 0.01, 1.0); // the light's size widens the highlight
  let a2 = a * a;
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let DV = a2 / (PI * dd * dd) * 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2) + 1e-4); // GGX
  let fr = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
  let kd = alb * (1.0 - metal);
  let fg = floorGlow(y); let au = ambUp();
  var o: Lit;
  o.dir = U.key.rgb * (kd * mix(0.5, nl, wN) + (wN * PI * DV * nl) * fr);
  o.amb = kd * mix(0.5 * (fg + au), mix(fg, au, 0.5 + 0.5 * n.y), wN);
  let c = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04); // split-sum fit (Karis)
  let a004 = min(c.x * c.x, exp2(-9.28 * nv)) * c.x + c.y;
  let ab = vec2f(-1.04, 1.04) * a004 + c.zw;
  o.env = wN * (f0 * ab.x + ab.y) * envS(reflect(-v, n), rough, y);
  return o;
}
${usesOC ? `
// Fraction of the light inside a cone (apex p, axis dir, k = 2 tan(half-angle)) that is not blocked by the volume.
// One sample per step; a step is as long as the cone is wide there and reads the pyramid level whose voxels have
// that size, so each sample accounts for one voxel along the axis. The steps are laid out from the far end (where
// the cone leaves the domain, or 'range') towards the apex, and the one step that is cut at the near end (the apex,
// or where the cone enters the domain) reads a voxel of its own length: cutting a coarse step in any cruder way
// shows as ripples in the shadow. Occluders fade out towards 'range'.
fn cone(p: vec3f, dir: vec3f, k: f32, tmin: f32, range: f32) -> f32 {
  let ext = vec3f(U.eye.w, 1.0, U.fw.w); let h = U.light.w;
  let dg = select(dir, vec3f(1e-6), abs(dir) < vec3f(1e-6));
  let bh = boxHit(p, dg, vec3f(0.0), ext);
  let t0 = max(bh.x, tmin);
  var t = min(bh.y, range); // far end of the current step
  let w = dir * dir;
  let g = k / (1.0 + 0.5 * k); // step length / far end, from: length = k * distance of the step's centre
  var tr = 1.0;
  for (var i = 0; i < 48; i++) {
    if (t - t0 < 1e-3 * h) { break; }
    let dm = max(2.0 * h, g * t);
    let st = min(dm, t - t0);
    let vx = max(st, 2.0 * h); // voxel size read by this step
    let tm = t - 0.5 * st;
    var tv = dot(textureSampleLevel(OC, SM, (p + tm * dir) / ext, log2(vx / (2.0 * h))).rgb, w);
    if (st < vx) { tv = pow(tv, st / vx); }
    let f = tm / range;
    tr *= mix(tv, 1.0, f * f);
    if (tr < 0.004) { break; }
    t -= dm;
  }
  return tr;
}` : ''}
${F.ao ? `
// ambient light at p with normal n relative to the unoccluded value (rgb), and the mean visibility (a)
fn ambient(p: vec3f, n: vec3f) -> vec4f {
  let sg = select(-1.0, 1.0, n.z >= 0.0); // orthonormal basis (Duff et al.)
  let a = -1.0 / (sg + n.z); let b = n.x * n.y * a;
  let t1 = vec3f(1.0 + sg * n.x * n.x * a, sg * b, -sg * n.x); let t2 = vec3f(b, sg + n.y * n.y * a, -n.y);
  var cs = array<vec4f, ${F.ao}>(${cones.c.map(c => `vec4f(${c.map(fl).join(', ')})`).join(', ')});
  var num = vec3f(0.0); var den = vec3f(0.0); var vis = 0.0;
  for (var i = 0; i < ${F.ao}; i++) {
    let c = cs[i];
    let dir = c.x * t1 + c.y * t2 + c.z * n;
    let e = c.w * envD(dir, p.y);
    let tr = cone(p, dir, ${fl(2 * cones.tan)}, 0.0, U.sky.w);
    num += tr * e; den += e; vis += c.w * tr;
  }
  return vec4f(num / max(den, vec3f(1e-5)), vis);
}
// Sky visibility of a floor point: one cone up and four tilted outwards. Outside of the domain's footprint the cones
// start at the nearest footprint point and the occlusion fades with the distance (a cone that starts next to the
// domain would miss it, which leaves a hard edge along the footprint).
fn floorAO(pg: vec3f) -> f32 {
  let ext = vec3f(U.eye.w, 1.0, U.fw.w);
  let q = clamp(pg.xz, vec2f(0.0), ext.xz);
  let fd = 1.0 - length(pg.xz - q) / (0.5 * U.misc.z);
  if (fd <= 0.0) { return 1.0; }
  let p = vec3f(q.x, pg.y, q.y);
  var v = 0.36 * cone(p, vec3f(0.0, 1.0, 0.0), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(0.5657, 0.6, 0.5657), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(-0.5657, 0.6, 0.5657), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(0.5657, 0.6, -0.5657), 1.2, 0.0, U.misc.z);
  v += 0.16 * cone(p, vec3f(-0.5657, 0.6, -0.5657), 1.2, 0.0, U.misc.z);
  return mix(1.0, v, fd * fd);
}` : ''}
fn backdrop(o: vec3f, d: vec3f) -> vec3f {
  let L = U.light.xyz;
  ${F.ground ? `if (d.y < -1e-5 && o.y > U.hor.w) {
    let pg = o + ((U.hor.w - o.y) / d.y) * d;
    let ext = vec3f(U.eye.w, 1.0, U.fw.w);
    let r = length(pg.xz - 0.5 * ext.xz) / U.gnd.w;
    let pool = mix(U.misc.x, 1.0, 1.0 / (1.0 + r * r * r * r));
    var sh = 1.0; var ao = 1.0;
    ${F.shadows ? 'sh = cone(pg, L, 2.0 * U.key.w, 0.0, 1e9);' : ''}
    ${F.ao ? 'ao = floorAO(pg);' : ''}
    return U.gnd.rgb * (U.key.rgb * (L.y * sh) + ambUp() * ao) * pool;
  }` : ''}
  return U.c0.rgb * U.misc.x * (1.0 + 0.10 * smoothstep(0.0, 0.5, d.y));
}
fn tonemap(c: vec3f) -> vec3f {
  ${F.tone === 'agx' ? `// AgX (Troy Sobotka) in the compact form of Benjamin Wrensch: inset matrix, log2 encoding, sigmoid fit, look, outset
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let mi = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0989611768448433, -0.0989611768448433, 1.15107367264116);
  var v = (clamp(log2(max(m * max(c, vec3f(0.0)), vec3f(1e-10))), vec3f(-12.47393), vec3f(4.026069)) + 12.47393) / 16.5;
  let v2 = v * v; let v4 = v2 * v2;
  v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
  v = pow(max(v, vec3f(0.0)), vec3f(U.post.z));
  let l = dot(v, vec3f(0.2126, 0.7152, 0.0722));
  return clamp(mi * (l + U.post.w * (v - l)), vec3f(0.0), vec3f(1.0));` : 'return pow(clamp(c, vec3f(0.0), vec3f(1.0)), vec3f(1.0 / 2.2));'}
}
fn render(pix: vec2u) -> vec3f {
  let W = u32(U.img.x); let H = u32(U.img.y);
  let uv = vec2f((f32(pix.x) + 0.5) / f32(W) * 2.0 - 1.0, 1.0 - (f32(pix.y) + 0.5) / f32(H) * 2.0);
  let o = U.eye.xyz;
  let d = normalize(U.fw.xyz + uv.x * U.rt.w * U.rt.xyz + uv.y * U.up.w * U.up.xyz);
  let L = U.light.xyz;
  let ext = vec3f(U.eye.w, 1.0, U.fw.w);
  let pixA = 2.0 * U.up.w / U.img.y; // angle of one pixel
  // arrows: sphere trace, only for rays that reach the arrows' bounding box
  // (a ray that passes within a pixel of an arrow covers it partly: antialiased edges)
  var tA = 1e9; var aA = 0.0;
  let ab = boxHit(o, d, U.alo.xyz, U.ahi.xyz);
  if (U.alo.w > 0.5 && ab.y >= ab.x) { var t = max(ab.x - 0.01, 0.0); var best = 1e9; var tb = 0.0;
    for (var k = 0; k < 160; k++) {
      let dd = sdArrows(o + t * d);
      if (dd < 0.0005) { tA = t; aA = 1.0; break; }
      if (dd < best * t) { best = dd / t; tb = t; }
      t += dd; if (t > ab.y + 0.05) { break; }
    }
    if (aA == 0.0 && best < pixA) { tA = tb; aA = 1.0 - best / pixA; } }
  // supports (clamped regions)
  var tW = 1e9;
  for (var k = 0; k < i32(U.load2.z); k++) {
    let sh = boxHit(o, d, U.slo[k].xyz, U.shi[k].xyz);
    if (sh.y > sh.x && sh.x < tW) { tW = sh.x; }
  }
  // clearance box (prescribed void envelope)
  var tC0 = 1e9; var tC1 = 1e9;
  if (U.cblo.w > 0.5) {
    let ch = boxHit(o, d, U.cblo.xyz, U.cbhi.xyz);
    if (ch.y > ch.x) { tC0 = ch.x; tC1 = ch.y; }
  }
  let bh = boxHit(o, d, vec3f(0.0), ext);
  let h = U.light.w;
  let dt = DT * h;
  var Tr = 1.0;
  // light collected along the ray, split by what scales it later: sky (occlusion), key (shadow), reflections, unlit
  var cAmb = vec3f(0.0); var cDir = vec3f(0.0); var cEnv = vec3f(0.0); var cFlat = vec3f(0.0);
  var gAcc = vec3f(0.0); var tAcc = 0.0; var wAcc = 0.0; // opacity-weighted gradient and depth
  var wallDone = false; var arrowDone = false; var c0Done = false; var c1Done = false;
  let t0 = bh.x${F.jitter ? ' + fract(52.9829189 * fract(dot(vec2f(pix), vec2f(0.06711056, 0.00583715)))) * dt' : ''};
  let tEnd = select(bh.x, bh.y, bh.y > bh.x);
  var nS = 0;
  if (tEnd > t0) { nS = i32(ceil((tEnd - t0) / dt)); }
  var k = 0; var done = false;
  var kp = -9; var php = 0.0; var fp = 0.0; var gp = vec3f(0.0); // previous sample (for the integral over the step)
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
      let t = t0 + f32(k) * dt;
      ${surf('t')}
      if (Tr < 0.004) { done = true; break; }
      let p = o + t * d;
      let vs = volAt(p);
      let ph = vs.a;
      // optical depth of the step that ends at this sample: sigma * mean of phi^power, with phi linear between
      // the two samples (exact integral); a point sample after skipped bricks
      let f1 = pow(ph, U.img.w + 1.0);
      var m = f1 / max(ph, 1e-6);
      var gc = vs.rgb;
      ${F.preint ? `if (kp == k - 1) {
        let dp = ph - php;
        if (abs(dp) > 0.004) { m = (f1 - fp) / ((U.img.w + 1.0) * dp); } else { m = 0.5 * (m + fp / max(php, 1e-6)); }
        gc = 0.5 * (gc + gp);
      }
      kp = k; php = ph; fp = f1; gp = vs.rgb;` : ''}
      let tau = U.img.z * m * DT;
      if (tau > 1e-4) {
        let a = 1.0 - exp(-tau);
        // gradient of the display volume (stored: 128 + 255 (phi(p + 2h) - phi(p - 2h)) / 2); outward normal = -gradient
        let gr = (gc * 2.0 - vec3f(256.0 / 255.0)) / (4.0 * h);
        let w = Tr * a;
        if (dot(gr, gr) * h * h < 1e-5) { // haze (no gradient): scatters the same in all directions, no reflections
          let kd = U.alb.rgb * (1.0 - U.f0.w);
          cAmb += w * kd * (0.5 * (floorGlow(p.y) + ambUp())); cDir += w * U.key.rgb * (0.5 * kd);
        } else {
          let sf = surfAt(p, gr);
          let lit = shade(sf.xyz, sf.w, -d, p.y, U.alb.rgb, U.f0.rgb, U.alb.w, U.f0.w);
          cAmb += w * lit.amb; cDir += w * lit.dir; cEnv += w * lit.env;
        }
        gAcc += w * gr; tAcc += w * (t - 0.5 * dt); wAcc += w;
        Tr *= 1.0 - a;
        if (Tr < 0.004) { // surfaces before the next lattice sample, then stop
          ${surf('select(1e9, t0 + f32(k + 1) * dt, k + 1 < nS)')}
          done = true; break;
        }
      }
      k++;
    }
  }
  if (!done) ${surf('1e9')}
  var col = cFlat;
  if (wAcc > 0.002) {
    // One shading point per pixel for the shadow and the occlusion: the opacity-weighted mean depth. On a surface
    // that is the surface; in haze the middle of what is visible. (The depth where the transmittance crosses 1/2
    // would jump wherever a thin layer in front of something reaches 50% opacity.)
    let ps = o + (tAcc / wAcc) * d;
    let sf = surfAt(ps, gAcc / wAcc);
    let nm = mix(-d, sf.xyz, sf.w); // haze has no normal: face the viewer
    let n = select(-d, nm / max(length(nm), 1e-5), length(nm) > 1e-3);
    let p = ps + n * (U.misc.y * h);
    var sh = 1.0; var am = vec4f(1.0);
    ${F.shadows ? 'sh = cone(p, L, 2.0 * U.key.w, 0.0, 1e9);' : ''}
    ${F.ao ? `am = ambient(p, n);
    { // brighter than plain occlusion for light materials: light bounces between the surfaces (Jimenez et al.)
      let al = U.alb.rgb; let x = am.rgb;
      am = vec4f(max(x, ((x * (2.0404 * al - 0.3324) + (-4.7951 * al + 0.6417)) * x + (2.7552 * al + 0.6903)) * x), am.a);
    }` : ''}
    // occlusion of the reflections (Lagarde)
    let so = clamp(pow(max(dot(n, -d), 0.0) + am.a, exp2(-16.0 * U.alb.w - 1.0)) - 1.0 + am.a, 0.0, 1.0);
    col += cAmb * am.rgb + cDir * sh + cEnv * so;
  }
  if (Tr > 0.004) { col += Tr * backdrop(o, d); }
  let vg = 1.0 - U.post.y * smoothstep(0.45, 1.3, length(vec2f(uv.x, uv.y * U.img.y / U.img.x)));
  var g = tonemap(col * (U.post.x * vg));
  ${F.dither ? 'g = clamp(g + vec3f((hash12(pix, 1u) + hash12(pix, 2u) - 1.0) / 255.0), vec3f(0.0), vec3f(1.0));' : ''}
  return g;
}
${entry}`;
}
