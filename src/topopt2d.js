// 2D phase-field topology optimization on WebGPU.
// Matrix-free Q1 elasticity, Galerkin geometric multigrid preconditioned CG, and three optimizers:
//   'lbfgs'   projected L-BFGS with Armijo backtracking and tight state solves (baseline)
//   'lbfgs1'  projected L-BFGS with one warm-started PCG step per design update, no line search
//   'mm'      majorize-minimize with the complementary-energy upper bound, k warm PCG steps per update
// Works in the browser and in Node (dawn.node); takes a GPUDevice.
import * as W from './wgsl.js';

const SIGMA = Math.SQRT2 / 6; // Modica-Mortola surface tension for psi = phi^2 (1-phi)^2

export function computeK0(nu) {
  const c = 1 / (1 - nu * nu);
  const D = [[c, c * nu, 0], [c * nu, c, 0], [0, 0, c * (1 - nu) / 2]];
  const g = [-1 / Math.sqrt(3), 1 / Math.sqrt(3)];
  const xi = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
  const K = new Float64Array(64);
  for (const a of g) for (const b of g) {
    const B = [new Float64Array(8), new Float64Array(8), new Float64Array(8)];
    for (let i = 0; i < 4; i++) {
      const dx = 0.25 * xi[i][0] * (1 + xi[i][1] * b) * 2;
      const dy = 0.25 * xi[i][1] * (1 + xi[i][0] * a) * 2;
      B[0][2 * i] = dx; B[1][2 * i + 1] = dy; B[2][2 * i] = dy; B[2][2 * i + 1] = dx;
    }
    for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
      let s = 0;
      for (let p = 0; p < 3; p++) for (let q = 0; q < 3; q++) s += B[p][i] * D[p][q] * B[q][j];
      K[i * 8 + j] += 0.25 * s;
    }
  }
  return Float32Array.from(K);
}

const DEFAULTS = {
  nu: 0.3, // Poisson ratio
  pen: 3, emin: 1e-4, e0: 1,
  volPenalty: 1.5, // nu in J
  gamma: 0.05, // perimeter weight (relative to domain height)
  loadPad: 0, // >0: solid pad of this thickness (fraction of the height) on the loaded side of the load segment
  eps: 1.5, // interface parameter in cells
  phi0: 0.5,
  // multigrid
  omega: 0.6, nu1: 2, nu2: 2, maxCoarse: 200, smoother: 'gs', gsOmega: 1.0,
  // MM
  mmInner: 2, mmSteps: [1, 0.5, 0.25, 0.125], mmMove: 1, stateSteps: 1, rebuildEvery: 1, gate: 0.02, gateMode: 'energy', gateEnergy: 1e-3,
  designPrecond: 'sds', dmgOmega: 2 / 3, dmgCycles: 1, scaleMax: 1, sdsPasses: 5, sdsW: 0.24, sdsTau: 0.15,
  // L-BFGS
  lbfgsM: 6, lbfgsMove: 0.1, tightTol: 1e-5, tightMaxIt: 400, armijo: 1e-4,
};

// slot layout in the scalar buffer S
export const SL = { STATE: 0, TIGHT: 64, TRUTH: 96, SCALE: 126, FF: 127, STATS: 128, MM: 256, LB: 512, NSLOTS: 4096 };
// buffer ids are global so that several solver instances (grid levels) can share op caches and bind each other's buffers
const BUFIDS = new WeakMap(); let NEXTID = 1;
export function bufId(b) { let i = BUFIDS.get(b); if (!i) { i = NEXTID++; BUFIDS.set(b, i); } return i; }

export class TopOpt2D {
  constructor(device, nelx, nely, opts = {}) {
    this.device = device;
    this.nelx = nelx; this.nely = nely;
    this.o = { ...DEFAULTS, ...opts };
    this.N = nelx * nely;
    this.pipes = new Map(); this.ops = new Map(); this.progs = new Map();
    this.iter = 0;
    this.timing = false;
    this.buildLevels();
    this.alloc();
    this.lb = { pairs: [], k: 0 };
  }

  // ------------------------------------------------------------------ infra
  buf(bytes, extra = 0) {
    const b = this.device.createBuffer({
      size: Math.max(16, Math.ceil(bytes / 16) * 16),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST | extra,
    });
    bufId(b);
    return b;
  }
  id(b) { return bufId(b); }
  pipe(key, codeFn) {
    let p = this.pipes.get(key);
    if (!p) {
      const module = this.device.createShaderModule({ code: codeFn() });
      p = this.device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      this.pipes.set(key, p);
    }
    return p;
  }
  // words: array of [type, value]; binds: {index: buffer}; threads: number of invocations (or {wg: n})
  op(key, codeFn, words, binds, threads) {
    const bk = Object.entries(binds).map(([k, b]) => k + ':' + this.id(b)).join(',');
    const wk = words.map(w => w[1]).join(',');
    const okey = key + '|' + bk + '|' + wk + '|' + JSON.stringify(threads);
    let o = this.ops.get(okey);
    if (o) return o;
    const pipeline = this.pipe(key, codeFn);
    const nw = Math.ceil(words.length / 4) * 4;
    const ab = new ArrayBuffer(nw * 4);
    const dv = new DataView(ab);
    words.forEach(([t, v], i) => {
      if (t === 'f') dv.setFloat32(i * 4, v, true);
      else if (t === 'i') dv.setInt32(i * 4, v, true);
      else dv.setUint32(i * 4, v, true);
    });
    const ub = this.device.createBuffer({ size: ab.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(ub, 0, new Uint8Array(ab));
    const entries = [{ binding: 0, resource: { buffer: ub } }];
    for (const [k, b] of Object.entries(binds)) entries.push({ binding: +k, resource: { buffer: b } });
    const bindGroup = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    let wx, wy;
    if (typeof threads === 'object') { wx = threads.wg; wy = 1; }
    else {
      const nwg = Math.max(1, Math.ceil(threads / W.WG));
      wx = Math.min(nwg, 32768); wy = Math.ceil(nwg / wx);
    }
    o = { pipeline, bindGroup, wx, wy, key };
    this.ops.set(okey, o);
    return o;
  }
  // op whose uniform buffer is owned by the caller (rewritten in place, e.g. every mouse move)
  opU(key, codeFn, ubuf, binds, threads) {
    const okey = key + '|U' + this.id(ubuf) + '|' + Object.entries(binds).map(([k, b]) => k + ':' + this.id(b)).join(',');
    let o = this.ops.get(okey);
    if (o) return o;
    const pipeline = this.pipe(key, codeFn);
    const entries = [{ binding: 0, resource: { buffer: ubuf } }];
    for (const [k, b] of Object.entries(binds)) entries.push({ binding: +k, resource: { buffer: b } });
    const nwg = Math.max(1, Math.ceil(threads / W.WG)), wx = Math.min(nwg, 32768);
    o = { pipeline, bindGroup: this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }), wx, wy: Math.ceil(nwg / wx), key };
    this.ops.set(okey, o);
    return o;
  }
  // vertical load -F spread over the nodes of a horizontal segment (center cx, cy; width w; all normalized to the domain)
  // only a 32-byte uniform and one float are written; returns the op to put into a command stream
  setSegmentLoad({ cx, cy, w, F }) {
    const nx = this.nelx + 1, ny = this.nely + 1;
    const iy = Math.min(ny - 1, Math.max(0, Math.round(cy * this.nely)));
    let ix0 = Math.round((cx - w / 2) * this.nelx), ix1 = Math.round((cx + w / 2) * this.nelx);
    ix0 = Math.min(nx - 1, Math.max(0, ix0)); ix1 = Math.min(nx - 1, Math.max(ix0, ix1));
    let cnt = 0;
    for (let ix = ix0; ix <= ix1; ix++) cnt++;
    const fy = -F / cnt;
    let ff = 0;
    for (let ix = ix0; ix <= ix1; ix++) ff += this.frHost[2 * (iy * nx + ix) + 1] * fy * fy;
    this.fNorm = Math.sqrt(ff);
    if (!this.loadU) this.loadU = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const ab = new ArrayBuffer(32), dv = new DataView(ab);
    [nx, ny, ix0, ix1, iy].forEach((v, i) => dv.setUint32(i * 4, v, true));
    dv.setFloat32(20, fy, true);
    this.device.queue.writeBuffer(this.loadU, 0, new Uint8Array(ab));
    this.device.queue.writeBuffer(this.S, SL.FF * 4, new Float32Array([ff]));
    this.segment = { ix0, ix1, iy };
    this.writePad();
    return this.opU('segload', W.loadShader, this.loadU, { 1: this.f, 2: this.FR }, nx * ny);
  }
  // solid pad above the load segment (below it when the load sits on the top edge); the force acts on its lower face
  writePad() {
    if (!(this.o.loadPad > 0) || !this.segment) return;
    const { ix0, ix1, iy } = this.segment, t = Math.max(2, Math.round(this.o.loadPad * this.nely));
    const ex0 = Math.max(0, Math.min(ix0, ix1 - 1)), ex1 = Math.min(this.nelx, Math.max(ix1, ix0 + 1));
    const ey0 = iy + t <= this.nely ? iy : Math.max(0, iy - t), ey1 = Math.min(this.nely, ey0 + t);
    if (!this.padU) this.padU = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.padU, 0, new Uint32Array([this.nelx, this.nely, ex0, ex1, ey0, ey1, 0, 0]));
  }
  // phases: [{name, ops}] ; returns optional timing
  encode(enc, phases) {
    for (const ph of phases) {
      const desc = {};
      if (this.timing && this.qset && this.qn + 2 <= this.qcap) {
        desc.timestampWrites = { querySet: this.qset, beginningOfPassWriteIndex: this.qn, endOfPassWriteIndex: this.qn + 1 };
        this.qnames.push(ph.name); this.qn += 2;
      }
      const pass = enc.beginComputePass(desc);
      for (const o of ph.ops) {
        pass.setPipeline(o.pipeline); pass.setBindGroup(0, o.bindGroup); pass.dispatchWorkgroups(o.wx, o.wy);
      }
      pass.end();
    }
  }
  enableTiming() {
    if (!this.device.features.has('timestamp-query')) return false;
    this.timing = true; this.qcap = 64;
    this.qset = this.device.createQuerySet({ type: 'timestamp', count: this.qcap });
    this.qres = this.device.createBuffer({ size: this.qcap * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.qrb = this.device.createBuffer({ size: this.qcap * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    this.qn = 0; this.qnames = [];
    return true;
  }
  // submit phases and optionally read back slot buffer; returns {S, times}
  async submit(phases, { read = true } = {}) {
    const enc = this.device.createCommandEncoder();
    if (this.timing) { this.qn = 0; this.qnames = []; }
    this.encode(enc, phases);
    if (read) enc.copyBufferToBuffer(this.S, 0, this.Srb, 0, SL.NSLOTS * 4);
    const useT = this.timing && this.qn > 0;
    if (useT) { enc.resolveQuerySet(this.qset, 0, this.qn, this.qres, 0); enc.copyBufferToBuffer(this.qres, 0, this.qrb, 0, this.qn * 8); }
    this.device.queue.submit([enc.finish()]);
    const out = {};
    if (read) {
      await this.Srb.mapAsync(GPUMapMode.READ);
      out.S = new Float32Array(this.Srb.getMappedRange().slice(0));
      this.Srb.unmap();
    }
    if (useT) {
      await this.qrb.mapAsync(GPUMapMode.READ);
      const t = new BigInt64Array(this.qrb.getMappedRange().slice(0, this.qn * 8));
      this.qrb.unmap();
      out.times = {};
      for (let i = 0; i < this.qnames.length; i++) {
        const ms = Number(t[2 * i + 1] - t[2 * i]) / 1e6;
        out.times[this.qnames[i]] = (out.times[this.qnames[i]] || 0) + ms;
      }
    }
    return out;
  }
  async readBuffer(b, bytes) {
    const rb = this.device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(b, 0, rb, 0, bytes);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return out;
  }

  // ------------------------------------------------------------------ setup
  buildLevels() {
    this.levels = [];
    let nex = this.nelx, ney = this.nely;
    for (;;) {
      this.levels.push({ nex, ney, nn: (nex + 1) * (ney + 1), ndof: 2 * (nex + 1) * (ney + 1) });
      if (2 * (nex + 1) * (ney + 1) <= this.o.maxCoarse || nex % 2 || ney % 2) break;
      nex /= 2; ney /= 2;
    }
    const c = this.levels[this.levels.length - 1];
    if (c.ndof > 1024) throw new Error(`coarsest level too large (${c.nex}x${c.ney}); use sizes divisible by powers of 2`);
    if (this.levels.length < 2) throw new Error('need at least two levels');
  }
  alloc() {
    const F = 4, N = this.N, nd = this.levels[0].ndof;
    // level 0 state vectors
    for (const n of ['v', 'r', 'p', 'q', 'z', 'ztmp', 'f', 'FR', 'vT', 'rT', 'pT', 'qT']) this[n] = this.buf(nd * F);
    this.E = this.buf(N * F);
    this.K0 = this.buf(64 * F);
    this.device.queue.writeBuffer(this.K0, 0, computeK0(this.o.nu));
    this.levels.forEach((lv, l) => {
      lv.ID = this.buf(lv.ndof * F); lv.r = this.buf(lv.ndof * F); lv.BI = this.buf(lv.nn * 16);
      if (l > 0) {
        lv.KE = this.buf(lv.nex * lv.ney * 64 * F);
        lv.xA = this.buf(lv.ndof * F); lv.xB = this.buf(lv.ndof * F); lv.b = this.buf(lv.ndof * F);
      }
    });
    const c = this.levels[this.levels.length - 1];
    this.Adense = this.buf(c.ndof * c.ndof * F);
    // design
    for (const n of ['phi', 'phiT', 'g', 'gT', 'SE', 'AE', 'dq', 'lin']) this[n] = this.buf(N * F); // lin: MG/OPT linear term (zero on the finest level)
    this.cand = this.buf(N * 16);
    // scalar multigrid hierarchy on the design grid (Helmholtz-preconditioned design steps)
    this.dlev = [];
    { let nex = this.nelx, ney = this.nely;
      for (;;) {
        const n = nex * ney;
        this.dlev.push({ nex, ney, n, H: this.buf(n * F), B: this.buf(n * F), X: this.buf(n * F), Y: this.buf(n * F), R: this.buf(n * F) });
        if (n <= 512 || nex % 2 || ney % 2) break;
        nex /= 2; ney /= 2;
      } }
    this.lbS = []; this.lbY = [];
    for (let i = 0; i < this.o.lbfgsM; i++) { this.lbS.push(this.buf(N * F)); this.lbY.push(this.buf(N * F)); }
    // reductions
    this.maxParts = 1024;
    this.PART = this.buf(this.maxParts * 32);
    this.S = this.buf(SL.NSLOTS * F);
    this.device.queue.writeBuffer(this.S, SL.SCALE * 4, new Float32Array([1]));
    this.Srb = this.device.createBuffer({ size: SL.NSLOTS * F, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  // design uniform words
  dpWords(sbase = 0) {
    const o = this.o;
    const s = o.mmSteps;
    return [['u', this.nelx], ['u', this.nely], ['u', this.N], ['f', o.pen],
      ['f', o.emin], ['f', o.e0], ['f', o.volPenalty / this.N], ['f', o.gamma / (SIGMA * this.nely)],
      ['f', o.eps], ['f', 1 / (this.Cref || 1)], ['f', o.mmMove], ['u', sbase],
      ['f', s[0]], ['f', s[1]], ['f', s[2]], ['f', s[3]],
      ...this.gateWords()];
  }
  // gate: design moves only while the tracked state is accurate.
  //   'energy' (default): r.z (precond. residual, ~ energy-norm error^2 = C - L(v)) <= gate * f.v   -> relative compliance error
  //   'residual'        : |r|^2 <= gate^2 |f|^2
  gateWords() {
    const o = this.o;
    const sm = ['f', o.scaleMax];
    if (!(o.gate > 0)) return [['u', SL.STATS + 2], ['f', 1e30], ['u', SL.FF], sm];
    if (o.gateMode === 'residual') return [['u', SL.STATS + 2], ['f', o.gate * o.gate], ['u', SL.FF], sm];
    return [['u', SL.STATE + 2 * (Math.max(o.stateSteps, 1) - 1)], ['f', o.gateEnergy], ['u', SL.STATS], sm];
  }
  setParams(p) { Object.assign(this.o, p); this.progs.clear(); }

  // scene: {loads:[{x,y,fx,fy,r}], supports:[{x,y,r,fix:'xy'|'x'|'y'}]}  coords normalized to [0,1], r relative to height
  setScene(scene) {
    this.scene = scene;
    const nx = this.nelx + 1, ny = this.nely + 1, nd = 2 * nx * ny;
    const f = new Float32Array(nd), fr = new Float32Array(nd).fill(1);
    const near = (x, y, r) => {
      const cx = x * this.nelx, cy = y * this.nely, rc = Math.max(r * this.nely, 0.75);
      const out = [];
      for (let iy = Math.max(0, Math.floor(cy - rc - 1)); iy <= Math.min(ny - 1, Math.ceil(cy + rc + 1)); iy++)
        for (let ix = Math.max(0, Math.floor(cx - rc - 1)); ix <= Math.min(nx - 1, Math.ceil(cx + rc + 1)); ix++)
          if ((ix - cx) ** 2 + (iy - cy) ** 2 <= rc * rc) out.push(iy * nx + ix);
      if (!out.length) out.push(Math.round(cy) * nx + Math.round(cx));
      return out;
    };
    const inRect = ([x0, y0, x1, y1]) => {
      const out = [];
      for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
        const x = ix / this.nelx, y = iy / this.nely;
        if (x >= x0 - 1e-9 && x <= x1 + 1e-9 && y >= y0 - 1e-9 && y <= y1 + 1e-9) out.push(iy * nx + ix);
      }
      return out;
    };
    for (const s of scene.supports) {
      for (const n of (s.rect ? inRect(s.rect) : near(s.x, s.y, s.r ?? 0.02))) {
        if ((s.fix ?? 'xy').includes('x')) fr[2 * n] = 0;
        if ((s.fix ?? 'xy').includes('y')) fr[2 * n + 1] = 0;
      }
    }
    for (const l of scene.loads) {
      const ns = near(l.x, l.y, l.r ?? 0.02);
      for (const n of ns) { f[2 * n] += l.fx / ns.length; f[2 * n + 1] += l.fy / ns.length; }
    }
    for (let i = 0; i < nd; i++) f[i] *= fr[i];
    this.device.queue.writeBuffer(this.f, 0, f);
    this.device.queue.writeBuffer(this.FR, 0, fr);
    let ff = 0; for (let i = 0; i < nd; i++) ff += f[i] * f[i];
    this.fNorm = Math.sqrt(ff);
    this.frHost = fr;
    this.device.queue.writeBuffer(this.S, SL.FF * 4, new Float32Array([ff]));
    this.lb.pairs = []; // objective changed: reset quasi-Newton memory
  }
  // apply a new load/support configuration mid-run (keeps design, state and Cref)
  async changeScene(scene) {
    this.setScene(scene);
    this.lb.haveGrad = false; this.lb.havePrev = false; this.lb.pairs = [];
    this.progs.clear();
    await this.rebuild();
  }
  setPhi(arr) { this.device.queue.writeBuffer(this.phi, 0, arr); }

  // ------------------------------------------------------------------ op builders
  opMat(l, mode, X, Y, B) {
    const lv = this.levels[l];
    const binds = { 1: X, 2: Y };
    if (mode !== 'matvec') binds[3] = B;
    if (mode === 'jacobi') binds[4] = lv.ID;
    if (l === 0) Object.assign(binds, { 5: this.E, 6: this.K0, 7: this.FR });
    else binds[5] = lv.KE;
    return this.op(`op${l === 0 ? 0 : 1}${mode}`, () => W.opShader(l === 0, mode),
      [['u', lv.nex], ['u', lv.ney], ['f', this.o.omega], ['u', 0]], binds, lv.nn);
  }
  opJacobi0(l, B, Y) {
    const lv = this.levels[l];
    return this.op('jac0', W.jacobi0Shader, [['u', lv.ndof], ['f', this.o.omega]], { 1: B, 2: lv.ID, 3: Y }, lv.ndof);
  }
  opDiag(l) {
    const lv = this.levels[l];
    const binds = { 1: lv.ID };
    if (l === 0) Object.assign(binds, { 5: this.E, 6: this.K0, 7: this.FR }); else binds[5] = lv.KE;
    return this.op(`diag${l === 0 ? 0 : 1}`, () => W.diagShader(l === 0), [['u', lv.nex], ['u', lv.ney], ['f', 0], ['u', 0]], binds, lv.nn);
  }
  opBlockInv(l) {
    const lv = this.levels[l];
    const binds = { 1: lv.BI };
    if (l === 0) Object.assign(binds, { 5: this.E, 6: this.K0, 7: this.FR }); else binds[5] = lv.KE;
    return this.op(`binv${l === 0 ? 0 : 1}`, () => W.blockInvShader(l === 0), [['u', lv.nex], ['u', lv.ney], ['f', 0], ['u', 0]], binds, lv.nn);
  }
  opGS(l, X, B, color) {
    const lv = this.levels[l];
    const binds = { 1: X, 3: B, 4: lv.BI };
    if (l === 0) Object.assign(binds, { 5: this.E, 6: this.K0, 7: this.FR }); else binds[5] = lv.KE;
    const ncx = Math.floor((lv.nex + 1 - (color % 2) + 1) / 2), ncy = Math.floor((lv.ney + 1 - (color >> 1) + 1) / 2);
    return this.op(`gs${l === 0 ? 0 : 1}`, () => W.gsShader(l === 0), [['u', lv.nex], ['u', lv.ney], ['f', this.o.gsOmega], ['u', color]], binds, ncx * ncy);
  }
  opCoarsen(l) { // build level l (>=1) from level l-1
    const lc = this.levels[l];
    const binds = { 1: lc.KE };
    if (l === 1) Object.assign(binds, { 5: this.E, 6: this.K0, 7: this.FR }); else binds[5] = this.levels[l - 1].KE;
    return this.op(`coarsen${l === 1 ? 0 : 1}`, () => W.coarsenShader(l === 1), [['u', lc.nex], ['u', lc.ney]], binds, lc.nex * lc.ney);
  }
  opRestrict(lc, RF, BC) {
    const c = this.levels[lc];
    return this.op('restrict', W.restrictShader, [['u', c.nex], ['u', c.ney]], { 1: RF, 2: BC }, c.nn);
  }
  opProlong(lf, XC, XF) {
    const f = this.levels[lf];
    const binds = { 1: XC, 2: XF };
    if (lf === 0) binds[3] = this.FR;
    return this.op(`prolong${lf === 0 ? 0 : 1}`, () => W.prolongShader(lf === 0), [['u', f.nex], ['u', f.ney]], binds, f.nn);
  }
  opCoarseFactor() {
    const L = this.levels.length - 1, c = this.levels[L];
    return this.op('cfactor', W.coarseFactorShader, [['u', c.nex], ['u', c.ney], ['u', c.ndof]], { 1: this.Adense, 5: c.KE }, { wg: 1 });
  }
  opCoarseSolve(B, X) {
    const c = this.levels[this.levels.length - 1];
    return this.op('csolve', W.coarseSolveShader, [['u', c.nex], ['u', c.ney], ['u', c.ndof]], { 1: this.Adense, 2: B, 3: X }, { wg: 1 });
  }
  // vector reduction: spec name -> slots
  opReduce(name, spec, binds, n, slots, words = null) {
    const nparts = Math.min(this.maxParts, Math.max(1, Math.ceil(n / 256)));
    const b = { 1: this.PART };
    binds.forEach((x, k) => { b[k + 2] = x; });
    const isDesign = !!words;
    const w = words || [['u', n], ['u', 0], ['u', 0], ['u', 0]];
    const p1 = this.op('red_' + name, () => W.reduceShader({
      uniformStruct: isDesign ? W.designStruct : 'struct U { n: u32, p0: u32, p1: u32, p2: u32 };',
      helpers: isDesign ? W.designHelpers : '',
      bindings: spec.bindings, expr: spec.expr,
    }), w, b, { wg: nparts });
    const sw = [['u', nparts]];
    for (let k = 0; k < 8; k++) sw.push(['i', slots[k] ?? -1]);
    const p2 = this.op('redfinal', W.reduceFinalShader, sw, { 1: this.PART, 2: this.S }, { wg: 1 });
    return [p1, p2];
  }
  dot(A, B, slot, n) {
    return this.opReduce('dot', { bindings: [{ name: 'A' }, { name: 'B' }], expr: 'c0.x = A[i] * B[i];' }, [A, B], n, [slot]);
  }
  // r.z and r.r in one pass
  dotRZ(R, Z, sRZ, sRR, n) {
    return this.opReduce('dotrz', { bindings: [{ name: 'A' }, { name: 'B' }], expr: 'c0.x = A[i] * B[i]; c0.y = A[i] * A[i];' }, [R, Z], n, [sRZ, sRR]);
  }
  vec(kind, Y, X, n, c = 1, ia = -1, ib = -1, id = -1) {
    const binds = { 1: this.S, 2: Y };
    if (kind !== 'scale') binds[3] = X;
    return this.op('vec' + kind, () => W.vecShader(kind), [['u', n], ['f', c], ['i', ia], ['i', ib], ['i', id]], binds, n);
  }
  dop(name, codeFn, binds, sbase = 0) { return this.op(name, codeFn, this.dpWords(sbase), binds, this.N); }

  // ------------------------------------------------------------------ design-space multigrid
  // approx. solve (H + c L) x = b on the design grid with one V-cycle; returns the buffer with x (level 0)
  designMGOps(ops) {
    const c0 = this.o.gamma / (SIGMA * this.nely) * this.o.eps, w = this.o.dmgOmega, L = this.dlev.length - 1;
    const sw = (l) => [['u', this.dlev[l].nex], ['u', this.dlev[l].ney], ['f', c0 * 2 ** l], ['f', w]];
    for (let l = 1; l <= L; l++) {
      const c = this.dlev[l];
      ops.push(this.op('dm_restrict', W.scalarRestrictShader, [['u', c.nex], ['u', c.ney]], { 1: this.dlev[l - 1].H, 2: c.H }, c.n));
    }
    const rec = (l) => {
      const v = this.dlev[l];
      const nsm = l === L ? 24 : 2;
      ops.push(this.op('dm_jac0', () => W.scalarOpShader('jac0'), sw(l), { 2: v.X, 3: v.B, 4: v.H }, v.n));
      let cur = v.X, oth = v.Y;
      for (let k = 1; k < nsm; k++) { ops.push(this.op('dm_jac', () => W.scalarOpShader('jac'), sw(l), { 1: cur, 2: oth, 3: v.B, 4: v.H }, v.n)); [cur, oth] = [oth, cur]; }
      if (l === L) return cur;
      ops.push(this.op('dm_res', () => W.scalarOpShader('res'), sw(l), { 1: cur, 2: v.R, 3: v.B, 4: v.H }, v.n));
      const c = this.dlev[l + 1];
      ops.push(this.op('dm_restrict', W.scalarRestrictShader, [['u', c.nex], ['u', c.ney]], { 1: v.R, 2: c.B }, c.n));
      const xc = rec(l + 1);
      ops.push(this.op('dm_prolong', W.scalarProlongShader, [['u', v.nex], ['u', v.ney]], { 1: xc, 2: cur }, v.n));
      for (let k = 0; k < 2; k++) { ops.push(this.op('dm_jac', () => W.scalarOpShader('jac'), sw(l), { 1: cur, 2: oth, 3: v.B, 4: v.H }, v.n)); [cur, oth] = [oth, cur]; }
      return cur;
    };
    return rec(0);
  }

  // ------------------------------------------------------------------ programs
  vcycleOps(ops, rhs, out) {
    const L = this.levels.length - 1;
    const { nu1, nu2 } = this.o;
    if (this.o.smoother === 'gs') {
      const recGS = (l, b) => {
        const lv = this.levels[l];
        if (l === L) { ops.push(this.opCoarseSolve(b, lv.xA)); return lv.xA; }
        const x = l === 0 ? out : lv.xA;
        ops.push(this.vec('scale', x, null, lv.ndof, 0));
        for (let s = 0; s < nu1; s++) for (let c = 0; c < 4; c++) ops.push(this.opGS(l, x, b, c));
        ops.push(this.opMat(l, 'resid', x, lv.r, b));
        const nb = this.levels[l + 1].b;
        ops.push(this.opRestrict(l + 1, lv.r, nb));
        const xc = recGS(l + 1, nb);
        ops.push(this.opProlong(l, xc, x));
        for (let s = 0; s < nu2; s++) for (let c = 3; c >= 0; c--) ops.push(this.opGS(l, x, b, c));
        return x;
      };
      recGS(0, rhs);
      return;
    }
    const rec = (l, b) => {
      const lv = this.levels[l];
      if (l === L) { ops.push(this.opCoarseSolve(b, lv.xA)); return lv.xA; }
      const bufs = l === 0 ? [out, this.ztmp] : [lv.xA, lv.xB];
      let cur = ((nu1 - 1) + nu2) % 2 === 0 ? 0 : 1;
      ops.push(this.opJacobi0(l, b, bufs[cur]));
      for (let s = 1; s < nu1; s++) { ops.push(this.opMat(l, 'jacobi', bufs[cur], bufs[1 - cur], b)); cur = 1 - cur; }
      ops.push(this.opMat(l, 'resid', bufs[cur], lv.r, b));
      const nb = this.levels[l + 1].b;
      ops.push(this.opRestrict(l + 1, lv.r, nb));
      const xc = rec(l + 1, nb);
      ops.push(this.opProlong(l, xc, bufs[cur]));
      for (let s = 0; s < nu2; s++) { ops.push(this.opMat(l, 'jacobi', bufs[cur], bufs[1 - cur], b)); cur = 1 - cur; }
      return bufs[cur];
    };
    const res = rec(0, rhs);
    if (res !== out) throw new Error('vcycle parity');
  }
  smootherSetup(l) { return this.o.smoother === 'gs' ? this.opBlockInv(l) : this.opDiag(l); }
  hierarchyOps() {
    const ops = [this.smootherSetup(0)];
    for (let l = 1; l < this.levels.length; l++) { ops.push(this.opCoarsen(l)); if (l < this.levels.length - 1) ops.push(this.smootherSetup(l)); }
    ops.push(this.opCoarseFactor());
    return ops;
  }
  // k restarted-from-warm-start PCG steps on K v = f
  stateOps(k, X = this.v, R = this.r, P = this.p, Q = this.q, base = SL.STATE) {
    const nd = this.levels[0].ndof;
    const ops = [this.opMat(0, 'resid', X, R, this.f)];
    for (let j = 0; j < k; j++) {
      const rz = base + 2 * j, pq = base + 2 * j + 1;
      this.vcycleOps(ops, R, this.z);
      ops.push(...this.dotRZ(R, this.z, rz, base + 40, nd));
      if (j === 0) ops.push(this.vec('copy', P, this.z, nd));
      else ops.push(this.vec('xpby', P, this.z, nd, 1, rz, -1, rz - 2));
      ops.push(this.opMat(0, 'matvec', P, Q));
      ops.push(...this.dot(P, Q, pq, nd));
      ops.push(this.vec('axpy', X, P, nd, 1, rz, -1, pq));
      ops.push(this.vec('axpy', R, Q, nd, -1, rz, -1, pq));
    }
    return ops;
  }
  // stats for the current (approximate) state: f.v, r.v, r.r ; design objective parts
  statsOps(X = this.v, R = this.r, base = SL.STATS) {
    const nd = this.levels[0].ndof;
    return [
      ...this.opReduce('stats', {
        bindings: [{ name: 'F' }, { name: 'V' }, { name: 'R' }],
        expr: 'c0 = vec4f(F[i] * V[i], R[i] * V[i], R[i] * R[i], 0.0);',
      }, [this.f, X, R], nd, [base, base + 1, base + 2]),
      ...this.opReduce('dobj', W.designReduce.objective, [this.phi], this.N, [base + 3, base + 4, base + 5], this.dpWords()),
    ];
  }

  // tight PCG solve (warm started) — returns iterations
  async tightSolve(tol = this.o.tightTol, maxIt = this.o.tightMaxIt, which = 'main') {
    const [X, R, P, Q, base] = which === 'main' ? [this.v, this.r, this.p, this.q, SL.TIGHT] : [this.vT, this.rT, this.pT, this.qT, SL.TRUTH];
    const nd = this.levels[0].ndof;
    const key = 'tight' + which;
    let pr = this.progs.get(key);
    if (!pr) {
      const init = [this.opMat(0, 'resid', X, R, this.f)];
      this.vcycleOps(init, R, this.z);
      init.push(...this.dotRZ(R, this.z, base + 1, base + 4, nd));
      init.push(this.vec('copy', P, this.z, nd));
      const batch = [];
      for (let j = 0; j < 2; j++) {
        const cur = base + 1 + j, nxt = base + 1 + (1 - j), pq = base + 3;
        batch.push(this.opMat(0, 'matvec', P, Q));
        batch.push(...this.dot(P, Q, pq, nd));
        batch.push(this.vec('axpy', X, P, nd, 1, cur, -1, pq));
        batch.push(this.vec('axpy', R, Q, nd, -1, cur, -1, pq));
        this.vcycleOps(batch, R, this.z);
        batch.push(...this.dotRZ(R, this.z, nxt, base + 4, nd));
        batch.push(this.vec('xpby', P, this.z, nd, 1, nxt, -1, cur));
      }
      pr = { init, batch };
      this.progs.set(key, pr);
    }
    const fn = this.fNorm || 1;
    let res = await this.submit([{ name: 'solve', ops: pr.init }]);
    let it = 0;
    let rel = Math.sqrt(Math.max(res.S[base + 4], 0)) / fn;
    while (rel > tol && it < maxIt) {
      const nb = it < 8 ? 1 : 3;
      const ph = [];
      for (let b = 0; b < nb; b++) ph.push(...pr.batch);
      res = await this.submit([{ name: 'solve', ops: ph }]);
      it += 2 * nb;
      rel = Math.sqrt(Math.max(res.S[base + 4], 0)) / fn;
    }
    this.lastSolve = { it, rel };
    return it;
  }

  async rebuild() { await this.submit([{ name: 'hier', ops: [this.op('interp', W.interpShader, this.dpWords(), { 1: this.phi, 2: this.E }, this.N), ...this.hierarchyOps()] }], { read: false }); }

  // reference compliance for normalization: uniform design phi0, tight solve
  async init(phi0 = this.o.phi0) {
    this.setPhi(new Float32Array(this.N).fill(phi0));
    this.device.queue.writeBuffer(this.v, 0, new Float32Array(this.levels[0].ndof));
    await this.rebuild();
    await this.tightSolve(1e-6, 1000);
    const r = await this.submit([{ name: 's', ops: this.statsOps() }]);
    this.Cref = r.S[SL.STATS];
    this.progs.clear();
    this.iter = 0;
    this.lb.pairs = [];
    return this.Cref;
  }

  // objective pieces from slots
  objFromS(S, base = SL.STATS) {
    const fv = S[base], rv = S[base + 1];
    const C = (fv + rv) / this.Cref; // variational estimate 2 f.v - v.K.v = f.v + r.v
    const vol = S[base + 3], per = S[base + 4], phisum = S[base + 5];
    return { J: C + vol + per, C, Cfv: fv / this.Cref, vol, per, volFrac: phisum / this.N, res: Math.sqrt(Math.max(S[base + 2], 0)) / (this.fNorm || 1) };
  }

  // ------------------------------------------------------------------ MM iteration
  mmProgram() {
    const key = 'mm';
    let pr = this.progs.get(key);
    if (pr) return pr;
    const o = this.o;
    const state = this.stateOps(o.stateSteps);
    const stats = [...this.statsOps(),
      this.dop('energy', W.elemEnergyShader, { 1: this.v, 2: this.SE, 3: this.K0, 4: this.FR }),
      this.dop('mmprep', W.mmPrepShader, { 1: this.phi, 2: this.SE, 3: this.AE })];
    const design = [];
    for (let t = 0; t < o.mmInner; t++) {
      const sb = SL.MM + 8 * t;
      if (o.designPrecond === 'sds') {
        const d0 = this.dlev[0];
        design.push(this.dop('sds_grad', W.sdsGradShader, { 1: this.phi, 2: this.AE, 3: this.lin, 4: d0.X }));
        const dw = [['u', this.nelx], ['u', this.nely], ['f', o.sdsW], ['u', 0]];
        let cur = d0.X, oth = d0.Y;
        const blur = () => {
          for (let p = 0; p < o.sdsPasses; p++) {
            design.push(this.op('diffx', () => W.diff1dShader(0), dw, { 1: cur, 2: oth }, this.N));
            [cur, oth] = [oth, cur];
            design.push(this.op('diffy', () => W.diff1dShader(1), dw, { 1: cur, 2: oth }, this.N));
            [cur, oth] = [oth, cur];
          }
        };
        blur();
        const sw = this.dpWords(); sw[10] = ['f', o.sdsTau];
        design.push(this.op('sds_scale', W.sdsScaleShader, sw, { 1: cur, 2: oth, 3: this.phi }, this.N));
        [cur, oth] = [oth, cur];
        blur();
        design.push(this.dop('dladder', W.dirLadderShader, { 1: this.phi, 2: cur, 3: this.cand, 4: this.S }));
      } else if (o.designPrecond === 'mg') {
        const d0 = this.dlev[0];
        design.push(this.dop('dprep', W.designPrepShader, { 1: this.phi, 2: this.AE, 3: this.lin, 4: d0.B, 5: d0.H }));
        const x = this.designMGOps(design);
        design.push(this.dop('dladder', W.dirLadderShader, { 1: this.phi, 2: x, 3: this.cand, 4: this.S }));
      } else design.push(this.dop('mmcand', W.mmCandShader, { 1: this.phi, 2: this.AE, 3: this.cand, 4: this.lin }));
      design.push(...this.opReduce('mmeval', W.designReduce.mmEval, [this.phi, this.AE, this.cand, this.lin], this.N, [sb, sb + 1, sb + 2, sb + 3, sb + 4], this.dpWords()));
      design.push(this.dop('mmsel', W.mmSelectShader, { 1: this.phi, 2: this.cand, 3: this.S }, sb));
    }
    const update = [this.dop('interp', W.interpShader, { 1: this.phi, 2: this.E })];
    if (this.o.loadPad > 0 && this.padU) update.unshift(this.opU('pad', W.padShader, this.padU, { 1: this.phi }, this.N));
    const hier = this.hierarchyOps();
    pr = { state, stats, design, update, hier, diag0: [this.smootherSetup(0)] };
    this.progs.set(key, pr);
    return pr;
  }
  phasesMM() {
    const pr = this.mmProgram();
    const rebuild = (this.iter + 1) % this.o.rebuildEvery === 0;
    return [
      { name: 'state', ops: pr.state },
      { name: 'stats', ops: pr.stats },
      { name: 'design', ops: pr.design },
      { name: 'update', ops: [...pr.update, ...(rebuild ? pr.hier : pr.diag0)] },
    ];
  }
  async stepMM({ read = true } = {}) {
    if (this.o.tightState) await this.tightSolve(); // exact-state MM (stateSteps should be 0)
    const res = await this.submit(this.phasesMM(), { read });
    this.iter++;
    if (!read) return null;
    const st = this.objFromS(res.S);
    st.choice = [];
    for (let t = 0; t < this.o.mmInner; t++) st.choice.push(res.S[SL.MM + 8 * t + 5]);
    st.times = res.times;
    return st;
  }

  // ------------------------------------------------------------------ L-BFGS
  gradOps(X = this.v, G = this.g, PHI = this.phi) {
    return [this.dop('energy', W.elemEnergyShader, { 1: X, 2: this.SE, 3: this.K0, 4: this.FR }),
      this.dop('grad', W.gradShader, { 1: PHI, 2: this.SE, 3: G })];
  }
  // two-loop recursion producing descent direction in this.dq
  directionOps() {
    const N = this.N, ops = [];
    const pairs = this.lb.pairs; // [{S, Y, sYS, sYY}] oldest first
    ops.push(this.dop('maskg', W.maskGradShader, { 1: this.phi, 2: this.g, 3: this.dq }));
    const B = SL.LB + 100;
    for (let i = pairs.length - 1; i >= 0; i--) {
      ops.push(...this.dot(pairs[i].S, this.dq, B + i, N));
      ops.push(this.vec('axpy', this.dq, pairs[i].Y, N, -1, B + i, -1, pairs[i].sYS));
    }
    if (pairs.length) {
      const l = pairs[pairs.length - 1];
      ops.push(this.vec('scale', this.dq, null, N, 1, l.sYS, -1, l.sYY));
    } else {
      ops.push(this.vec('scale', this.dq, null, N, this.lb.h0 || 1));
    }
    for (let i = 0; i < pairs.length; i++) {
      ops.push(...this.dot(pairs[i].Y, this.dq, B + 50 + i, N));
      ops.push(this.vec('axpy', this.dq, pairs[i].S, N, 1, B + i, B + 50 + i, pairs[i].sYS));
    }
    ops.push(this.dop('negmask', W.negMaskShader, { 1: this.phi, 2: this.g, 3: this.dq }));
    ops.push(...this.dot(this.g, this.dq, SL.LB + 1, N)); // directional derivative
    ops.push(...this.dot(this.g, this.g, SL.LB + 2, N));
    return ops;
  }
  pushPair(phiNew, phiOld, gNew, gOld) {
    const m = this.o.lbfgsM;
    const slot = this.lb.k % m; this.lb.k++;
    const S = this.lbS[slot], Y = this.lbY[slot];
    const sYS = SL.LB + 10 + 2 * slot, sYY = SL.LB + 11 + 2 * slot;
    const ops = [this.dop('pair', W.pairShader, { 1: phiNew, 2: phiOld, 3: gNew, 4: gOld, 5: S, 6: Y }),
      ...this.dot(Y, S, sYS, this.N), ...this.dot(Y, Y, sYY, this.N)];
    return { ops, pair: { S, Y, sYS, sYY } };
  }
  acceptPair(S, pair) {
    const ys = S[pair.sYS], yy = S[pair.sYY];
    this.lb.pairs = this.lb.pairs.filter(p => p.S !== pair.S);
    if (ys > 1e-12 * Math.max(yy, 1e-30) && ys > 0) {
      this.lb.pairs.push(pair);
      if (this.lb.pairs.length > this.o.lbfgsM) this.lb.pairs.shift();
      return true;
    }
    return false;
  }
  swapDesign() { [this.phi, this.phiT] = [this.phiT, this.phi]; [this.g, this.gT] = [this.gT, this.g]; }

  // baseline: projected L-BFGS + Armijo, tight solves
  async stepLBFGS() {
    const N = this.N;
    if (!this.lb.haveGrad) {
      await this.submit([{ name: 'u', ops: [this.dop('interp', W.interpShader, { 1: this.phi, 2: this.E }), ...this.hierarchyOps()] }], { read: false });
      await this.tightSolve();
      const r0 = await this.submit([{ name: 'g', ops: [...this.statsOps(), ...this.gradOps()] }]);
      this.lb.J = this.objFromS(r0.S).J;
      this.lb.haveGrad = true;
    }
    // direction
    let r = await this.submit([{ name: 'dir', ops: this.directionOps() }]);
    let gd = r.S[SL.LB + 1];
    if (!(gd < 0) || !this.lb.pairs.length) {
      // steepest descent fallback with normalized step (rms 0.05)
      const gg = r.S[SL.LB + 2];
      this.lb.h0 = 0.05 * Math.sqrt(N) / Math.sqrt(Math.max(gg, 1e-30));
      this.lb.pairs = [];
      r = await this.submit([{ name: 'dir', ops: this.directionOps() }]);
      gd = r.S[SL.LB + 1];
    }
    const J0 = this.lb.J;
    let alpha = 1, accepted = false, solves = 0, its = 0, st;
    for (let ls = 0; ls < 8; ls++) {
      const stepOp = this.op('step', W.stepShader, [['u', N], ['f', alpha], ['i', -1], ['i', -1], ['i', -1], ['f', 1e9]], { 1: this.S, 2: this.phiT, 3: this.phi, 4: this.dq }, N);
      // phiT, E(phiT), hierarchy, solve, objective + actual decrease g.(phiT-phi)
      await this.submit([{ name: 'trial', ops: [stepOp, this.dop('interp', W.interpShader, { 1: this.phiT, 2: this.E }), ...this.hierarchyOps()] }], { read: false });
      its += await this.tightSolve(); solves++;
      const lin = this.opReduce('lin', { bindings: [{ name: 'G' }, { name: 'A' }, { name: 'B' }], expr: 'c0.x = G[i] * (A[i] - B[i]);' }, [this.g, this.phiT, this.phi], N, [SL.LB + 3]);
      const stats = [
        ...this.opReduce('stats', { bindings: [{ name: 'F' }, { name: 'V' }, { name: 'R' }], expr: 'c0 = vec4f(F[i] * V[i], R[i] * V[i], R[i] * R[i], 0.0);' }, [this.f, this.v, this.r], this.levels[0].ndof, [SL.STATS, SL.STATS + 1, SL.STATS + 2]),
        ...this.opReduce('dobj', W.designReduce.objective, [this.phiT], N, [SL.STATS + 3, SL.STATS + 4, SL.STATS + 5], this.dpWords()),
      ];
      r = await this.submit([{ name: 'eval', ops: [...lin, ...stats] }]);
      st = this.objFromS(r.S);
      const dec = r.S[SL.LB + 3];
      if (st.J <= J0 + this.o.armijo * dec) { accepted = true; break; }
      alpha *= 0.5;
    }
    if (!accepted) {
      // restore state for phi
      this.lb.pairs = [];
      await this.submit([{ name: 'u', ops: [this.dop('interp', W.interpShader, { 1: this.phi, 2: this.E }), ...this.hierarchyOps()] }], { read: false });
      its += await this.tightSolve();
      this.iter++;
      return { J: J0, accepted: false, solves, its, alpha };
    }
    // gradient at new point into gT, pair, swap
    const pp = this.pushPair(this.phiT, this.phi, this.gT, this.g);
    r = await this.submit([{ name: 'g', ops: [...this.gradOps(this.v, this.gT, this.phiT), ...pp.ops] }]);
    this.acceptPair(r.S, pp.pair);
    this.swapDesign();
    this.lb.J = st.J;
    this.iter++;
    return { ...st, accepted: true, solves, its, alpha };
  }

  // unconditional one-cycle L-BFGS: k warm PCG steps, no line search, move limit
  async stepLBFGS1() {
    const N = this.N, o = this.o;
    const ops = [...this.stateOps(o.stateSteps), ...this.statsOps(), ...this.gradOps(this.v, this.gT, this.phi)];
    let pp = null;
    if (this.lb.havePrev) { pp = this.pushPair(this.phi, this.lb.prevPhi, this.gT, this.g); ops.push(...pp.ops); }
    let r = await this.submit([{ name: 'state', ops }]);
    const st = this.objFromS(r.S);
    if (pp) this.acceptPair(r.S, pp.pair);
    // g <- gT (current gradient); keep previous phi
    if (!this.lb.prevPhi) this.lb.prevPhi = this.buf(N * 4);
    const cp = [this.vec('copy', this.g, this.gT, N), this.vec('copy', this.lb.prevPhi, this.phi, N)];
    if (!this.lb.pairs.length) {
      const rr = await this.submit([{ name: 'gg', ops: [...cp, ...this.dot(this.g, this.g, SL.LB + 2, N)] }]);
      this.lb.h0 = 0.05 * Math.sqrt(N) / Math.sqrt(Math.max(rr.S[SL.LB + 2], 1e-30));
      cp.length = 0;
    }
    const step = this.op('step', W.stepShader, [['u', N], ['f', 1], ['i', -1], ['i', -1], ['i', -1], ['f', o.lbfgsMove]], { 1: this.S, 2: this.phiT, 3: this.phi, 4: this.dq }, N);
    const upd = [...cp, ...this.directionOps(), step, this.vec('copy', this.phi, this.phiT, N),
      this.dop('interp', W.interpShader, { 1: this.phi, 2: this.E }),
      ...((this.iter + 1) % o.rebuildEvery === 0 ? this.hierarchyOps() : [this.smootherSetup(0)])];
    await this.submit([{ name: 'design', ops: upd }], { read: false });
    this.lb.havePrev = true;
    this.iter++;
    return st;
  }

  // ------------------------------------------------------------------ evaluation helpers
  // accurate objective of the current design (separate state, not counted as optimizer work)
  async evalTrue(tol = 1e-6) {
    await this.tightSolve(tol, 2000, 'truth');
    const ops = [this.opMat(0, 'resid', this.vT, this.rT, this.f), ...this.statsOps(this.vT, this.rT, SL.STATS + 16)];
    const r = await this.submit([{ name: 'truth', ops }]);
    return this.objFromS(r.S, SL.STATS + 16);
  }
  async readPhi() { return this.readBuffer(this.phi, this.N * 4); }
  async readState() { return this.readBuffer(this.v, this.levels[0].ndof * 4); }
}
