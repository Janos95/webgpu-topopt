// 3D phase-field topology optimization on WebGPU: port of the 2D MM solver (src/topopt2d.js) to trilinear hexes.
// Same objective and optimizer (MM steps along the SDS direction, adaptive step scale, energy gate,
// k warm PCG steps per update); the state solver is PCG with a Galerkin geometric multigrid V-cycle
// (8-color block Gauss-Seidel). Level 1 is matrix-free Galerkin, coarser levels store element matrices.
import * as W2 from './wgsl.js';
import * as W from './wgsl3d.js';
import { TopOpt2D, SL } from './topopt2d.js';
export { SL };

const SIGMA = Math.SQRT2 / 6;

// 24x24 stiffness of a unit cube (E = 1), 2x2x2 Gauss; local node a = (a&1, a>>1&1, a>>2)
export function computeK0_3d(nu) {
  const lam = nu / ((1 + nu) * (1 - 2 * nu)), mu = 1 / (2 * (1 + nu));
  const D = [[lam + 2 * mu, lam, lam, 0, 0, 0], [lam, lam + 2 * mu, lam, 0, 0, 0], [lam, lam, lam + 2 * mu, 0, 0, 0],
    [0, 0, 0, mu, 0, 0], [0, 0, 0, 0, mu, 0], [0, 0, 0, 0, 0, mu]];
  const g = [-1 / Math.sqrt(3), 1 / Math.sqrt(3)];
  const K = new Float64Array(576);
  for (const gx of g) for (const gy of g) for (const gz of g) {
    const B = Array.from({ length: 6 }, () => new Float64Array(24));
    for (let a = 0; a < 8; a++) {
      const sx = (a & 1) ? 1 : -1, sy = (a >> 1 & 1) ? 1 : -1, sz = (a >> 2) ? 1 : -1;
      // dN/dx = 2 dN/dxi on the unit cube
      const dx = 0.25 * sx * (1 + sy * gy) * (1 + sz * gz), dy = 0.25 * sy * (1 + sx * gx) * (1 + sz * gz), dz = 0.25 * sz * (1 + sx * gx) * (1 + sy * gy);
      B[0][3 * a] = dx; B[1][3 * a + 1] = dy; B[2][3 * a + 2] = dz;
      B[3][3 * a] = dy; B[3][3 * a + 1] = dx;
      B[4][3 * a + 1] = dz; B[4][3 * a + 2] = dy;
      B[5][3 * a] = dz; B[5][3 * a + 2] = dx;
    }
    for (let i = 0; i < 24; i++) for (let j = 0; j < 24; j++) {
      let s = 0;
      for (let p = 0; p < 6; p++) for (let q = 0; q < 6; q++) s += B[p][i] * D[p][q] * B[q][j];
      K[i * 24 + j] += s / 8; // detJ = 1/8, unit weights
    }
  }
  return K;
}
// M_c = P_c^T K0 P_c : contribution of child c (unit stiffness) to its parent's 24x24 element matrix
export function galerkinRefs(K0) {
  const M = new Float32Array(8 * 576);
  for (let c = 0; c < 8; c++) {
    const Pm = new Float64Array(576); // child dof 3a+d <- parent dof 3b+d
    for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) {
      let w = 1;
      for (let d = 0; d < 3; d++) { const X = (((c >> d) & 1) + ((a >> d) & 1)) * 0.5; w *= ((b >> d) & 1) ? X : 1 - X; }
      for (let d = 0; d < 3; d++) Pm[(3 * a + d) * 24 + 3 * b + d] = w;
    }
    for (let i = 0; i < 24; i++) for (let j = 0; j < 24; j++) {
      let s = 0;
      for (let p = 0; p < 24; p++) { const pi = Pm[p * 24 + i]; if (!pi) continue; for (let q = 0; q < 24; q++) s += pi * K0[p * 24 + q] * Pm[q * 24 + j]; }
      M[c * 576 + i * 24 + j] = s;
    }
  }
  return M;
}

// device with the large storage limits the 3D grids need
export async function requestDevice3D(adapter) {
  const want = ['float32-filterable', 'timestamp-query'].filter(f => adapter.features.has(f));
  return adapter.requestDevice({
    requiredFeatures: want,
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
  });
}

export class TopOpt3D extends TopOpt2D {
  constructor(device, nelx, nely, nelz, opts = {}) {
    super(device, nelx, nely, { maxCoarse: 1024, relaxSteps: 1, ...opts, nelz });
  }
  // ------------------------------------------------------------------ setup
  buildLevels() {
    this.nelz = this.o.nelz;
    this.levels = [];
    let nex = this.nelx, ney = this.nely, nez = this.nelz;
    for (;;) {
      const nn = (nex + 1) * (ney + 1) * (nez + 1);
      this.levels.push({ nex, ney, nez, nn, ndof: 3 * nn, ne: nex * ney * nez });
      if (3 * nn <= this.o.maxCoarse || nex % 2 || ney % 2 || nez % 2) break;
      nex /= 2; ney /= 2; nez /= 2;
    }
    const c = this.levels.at(-1);
    if (c.ndof > 1024) throw new Error(`coarsest level too large (${c.nex}x${c.ney}x${c.nez}); use sizes divisible by powers of 2`);
    if (this.levels.length < 3) throw new Error('need at least three levels');
    this.levels.forEach((lv, l) => { lv.kind = l === 0 ? 0 : l === 1 ? 1 : 2; });
  }
  alloc() {
    const F = 4, nd = this.levels[0].ndof;
    this.N = this.nelx * this.nely * this.nelz;
    const N = this.N;
    for (const n of ['v', 'r', 'p', 'q', 'z', 'f']) this[n] = this.buf(nd * F);
    this.E = this.buf(N * F);
    const K0 = computeK0_3d(this.o.nu);
    this.K0host = K0;
    this.K0 = this.buf(576 * F); this.device.queue.writeBuffer(this.K0, 0, Float32Array.from(K0));
    this.M = this.buf(8 * 576 * F); this.device.queue.writeBuffer(this.M, 0, galerkinRefs(K0));
    this.levels.forEach((lv, l) => {
      lv.FR = this.buf(lv.ndof * F); lv.r = this.buf(lv.ndof * F); lv.BI = this.buf(lv.nn * 9 * F);
      if (l > 0) { lv.xA = this.buf(lv.ndof * F); lv.b = this.buf(lv.ndof * F); }
      if (l >= 2) lv.KE = this.buf(lv.ne * 576 * F);
    });
    this.FR = this.levels[0].FR;
    const c = this.levels.at(-1);
    this.Adense = this.buf(c.ndof * c.ndof * F);
    for (const n of ['phi', 'phiR', 'SE', 'AE', 'lin', 'dX', 'dY']) this[n] = this.buf(N * F);
    this.cand = this.buf(N * 16);
    this.maxParts = 1024;
    this.PART = this.buf(this.maxParts * 32);
    this.S = this.buf(SL.NSLOTS * F);
    this.device.queue.writeBuffer(this.S, SL.SCALE * 4, new Float32Array([1]));
    this.Srb = this.device.createBuffer({ size: SL.NSLOTS * F, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }
  get helpers() { return W2.designHelpers; }
  dpWords(sbase = 0) {
    const o = this.o, s = o.mmSteps;
    return [['u', this.nelx], ['u', this.nely], ['u', this.nelz], ['u', this.N],
      ['f', o.pen], ['f', o.emin], ['f', o.e0], ['f', o.volPenalty / this.N],
      ['f', o.gamma / (SIGMA * this.nely * this.nely)], ['f', o.eps], ['f', 1 / (this.Cref || 1)], ['f', o.mmMove],
      ['u', sbase], ['f', s[0]], ['f', s[1]], ['f', s[2]],
      ['f', s[3]], ...this.gateWords(), ['u', 0], ['u', 0], ['u', 0]];
  }
  // supports: [{rect: [x0,y0,z0,x1,y1,z1], fix}] in normalized coordinates; loads are set with setPatchLoad
  setScene(scene) {
    this.scene = scene;
    const lv0 = this.levels[0], nx = this.nelx + 1, ny = this.nely + 1, nz = this.nelz + 1;
    const fr = new Float32Array(lv0.ndof).fill(1);
    for (const s of scene.supports) {
      const [x0, y0, z0, x1, y1, z1] = s.rect, e = 1e-9;
      for (let iz = 0; iz < nz; iz++) for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
        const x = ix / this.nelx, y = iy / this.nely, z = iz / this.nelz;
        if (x < x0 - e || x > x1 + e || y < y0 - e || y > y1 + e || z < z0 - e || z > z1 + e) continue;
        const n = (iz * ny + iy) * nx + ix;
        for (let d = 0; d < 3; d++) if ((s.fix ?? 'xyz').includes('xyz'[d])) fr[3 * n + d] = 0;
      }
    }
    this.frHost = fr;
    // coarse masks: a coarse dof is fixed when the coinciding fine dof is
    let prev = fr;
    this.device.queue.writeBuffer(this.levels[0].FR, 0, fr);
    for (let l = 1; l < this.levels.length; l++) {
      const c = this.levels[l], f = this.levels[l - 1];
      const cx = c.nex + 1, cy = c.ney + 1, cz = c.nez + 1, fx = f.nex + 1, fy = f.ney + 1;
      const m = new Float32Array(c.ndof);
      for (let K = 0; K < cz; K++) for (let J = 0; J < cy; J++) for (let I = 0; I < cx; I++) {
        const nc = (K * cy + J) * cx + I, nf = (2 * K * fy + 2 * J) * fx + 2 * I;
        for (let d = 0; d < 3; d++) m[3 * nc + d] = prev[3 * nf + d];
      }
      this.device.queue.writeBuffer(c.FR, 0, m);
      prev = m;
    }
    this.device.queue.writeBuffer(this.f, 0, new Float32Array(lv0.ndof));
  }
  // vertical load F spread over a horizontal square patch centered at (cx, cy, cz) with side w (fraction of the length)
  setPatchLoad({ cx, cy, cz, w, wz, F }) {
    const nx = this.nelx + 1, ny = this.nely + 1, nz = this.nelz + 1;
    const iy = Math.min(ny - 1, Math.max(0, Math.round(cy * this.nely)));
    const hw = w * this.nelx / 2;
    const cl = (v, n) => Math.min(n - 1, Math.max(0, v));
    const ix0 = cl(Math.round(cx * this.nelx - hw), nx), ix1 = cl(Math.max(ix0, Math.round(cx * this.nelx + hw)), nx);
    const hz = wz !== undefined ? wz * this.nelz / 2 : hw; // wz: patch depth as a fraction of the domain depth
    const iz0 = cl(Math.round(cz * this.nelz - hz), nz), iz1 = cl(Math.max(iz0, Math.round(cz * this.nelz + hz)), nz);
    const cnt = (ix1 - ix0 + 1) * (iz1 - iz0 + 1), fy = -F / cnt;
    let ff = 0;
    for (let iz = iz0; iz <= iz1; iz++) for (let ix = ix0; ix <= ix1; ix++) ff += this.frHost[3 * ((iz * ny + iy) * nx + ix) + 1] * fy * fy;
    this.fNorm = Math.sqrt(ff);
    if (!this.loadU) this.loadU = this.device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const ab = new ArrayBuffer(48), dv = new DataView(ab);
    [nx, ny, nz, iy, ix0, ix1, iz0, iz1].forEach((v, i) => dv.setUint32(i * 4, v, true));
    dv.setFloat32(32, fy, true);
    this.device.queue.writeBuffer(this.loadU, 0, new Uint8Array(ab));
    this.device.queue.writeBuffer(this.S, SL.FF * 4, new Float32Array([ff]));
    this.patch = { ix0, ix1, iy, iz0, iz1 };
    return this.opU('patchload3', W.loadShader, this.loadU, { 1: this.f, 2: this.FR }, nx * ny * nz);
  }
  loadOps(load) { return [this.setPatchLoad(load)]; }

  // ------------------------------------------------------------------ op builders
  kindBinds(l, binds) {
    const lv = this.levels[l];
    binds[7] = lv.FR;
    if (lv.kind === 0) Object.assign(binds, { 5: this.E, 6: this.K0 });
    else if (lv.kind === 1) Object.assign(binds, { 5: this.E, 6: this.M });
    else binds[5] = lv.KE;
    return binds;
  }
  lw(l, color = 0) { const lv = this.levels[l]; return [['u', lv.nex], ['u', lv.ney], ['u', lv.nez], ['u', color], ['f', this.o.gsOmega], ['u', 0], ['u', 0], ['u', 0]]; }
  opMat(l, mode, X, Y, B) {
    const lv = this.levels[l], binds = { 1: X, 2: Y };
    if (mode === 'resid') binds[3] = B;
    return this.op(`op3_${lv.kind}${mode}`, () => W.opShader(lv.kind, mode), this.lw(l), this.kindBinds(l, binds), lv.nn);
  }
  opBlockInv(l) {
    const lv = this.levels[l];
    return this.op(`binv3_${lv.kind}`, () => W.blockInvShader(lv.kind), this.lw(l), this.kindBinds(l, { 1: lv.BI }), lv.nn);
  }
  opGS(l, X, B, color) {
    const lv = this.levels[l];
    const px = color & 1, py = (color >> 1) & 1, pz = color >> 2;
    const cnt = Math.floor((lv.nex + 1 - px + 1) / 2) * Math.floor((lv.ney + 1 - py + 1) / 2) * Math.floor((lv.nez + 1 - pz + 1) / 2);
    return this.op(`gs3_${lv.kind}`, () => W.gsShader(lv.kind), this.lw(l, color), this.kindBinds(l, { 1: X, 3: B, 4: lv.BI }), cnt);
  }
  opCoarsen(l) { // level l >= 2 from level l-1
    const c = this.levels[l], ck = this.levels[l - 1].kind;
    const binds = { 1: c.KE };
    if (ck === 1) Object.assign(binds, { 5: this.E, 6: this.M }); else binds[5] = this.levels[l - 1].KE;
    return this.op(`coarsen3_${ck}`, () => W.coarsenShader(ck), [['u', c.nex], ['u', c.ney], ['u', c.nez], ['u', 0]], binds, c.ne * 24);
  }
  opRestrict(lc, RF, BC) {
    const c = this.levels[lc];
    return this.op('restrict3', W.restrictShader, [['u', c.nex], ['u', c.ney], ['u', c.nez], ['u', 0]], { 1: RF, 2: BC, 3: c.FR }, c.nn);
  }
  opProlong(lf, XC, XF) {
    const f = this.levels[lf];
    return this.op('prolong3', W.prolongShader, [['u', f.nex], ['u', f.ney], ['u', f.nez], ['u', 0]], { 1: XC, 2: XF, 3: f.FR }, f.nn);
  }
  opCoarseFactor() {
    const c = this.levels.at(-1);
    return this.op('cfactor3', W.coarseFactorShader, [['u', c.nex], ['u', c.ney], ['u', c.nez], ['u', c.ndof]], { 1: this.Adense, 5: c.KE, 7: c.FR }, { wg: 1 });
  }
  opCoarseSolve(B, X) {
    const c = this.levels.at(-1);
    return this.op('csolve', W2.coarseSolveShader, [['u', c.nex], ['u', c.ney], ['u', c.ndof], ['u', 0]], { 1: this.Adense, 2: B, 3: X }, { wg: 1 });
  }
  opReduce(name, spec, binds, n, slots, words = null) {
    const nparts = Math.min(this.maxParts, Math.max(1, Math.ceil(n / 256)));
    const b = { 1: this.PART };
    binds.forEach((x, k) => { b[k + 2] = x; });
    const isDesign = !!words;
    const w = words || [['u', n], ['u', 0], ['u', 0], ['u', 0]];
    const p1 = this.op('red3_' + name, () => W2.reduceShader({
      uniformStruct: isDesign ? W.designStruct : 'struct U { n: u32, p0: u32, p1: u32, p2: u32 };',
      helpers: isDesign ? this.helpers : '', bindings: spec.bindings, expr: spec.expr,
    }), w, b, { wg: nparts });
    const sw = [['u', nparts]];
    for (let k = 0; k < 8; k++) sw.push(['i', slots[k] ?? -1]);
    const p2 = this.op('redfinal', W2.reduceFinalShader, sw, { 1: this.PART, 2: this.S }, { wg: 1 });
    return [p1, p2];
  }
  ek(name, decls, body) { return () => W.elemKernel(this.helpers, decls, body); }

  // ------------------------------------------------------------------ programs
  vcycleOps(ops, rhs, out) {
    const L = this.levels.length - 1, { nu1, nu2 } = this.o;
    const rec = (l, b) => {
      const lv = this.levels[l];
      if (l === L) { ops.push(this.opCoarseSolve(b, lv.xA)); return lv.xA; }
      const x = l === 0 ? out : lv.xA;
      ops.push(this.vec('scale', x, null, lv.ndof, 0));
      for (let s = 0; s < nu1; s++) for (let c = 0; c < 8; c++) ops.push(this.opGS(l, x, b, c));
      ops.push(this.opMat(l, 'resid', x, lv.r, b));
      const nb = this.levels[l + 1].b;
      ops.push(this.opRestrict(l + 1, lv.r, nb));
      const xc = rec(l + 1, nb);
      ops.push(this.opProlong(l, xc, x));
      for (let s = 0; s < nu2; s++) for (let c = 7; c >= 0; c--) ops.push(this.opGS(l, x, b, c));
      return x;
    };
    rec(0, rhs);
  }
  smootherSetup(l) { return this.opBlockInv(l); }
  hierarchyOps() {
    const L = this.levels.length - 1;
    const ops = [this.opBlockInv(0), this.opBlockInv(1)];
    for (let l = 2; l <= L; l++) { ops.push(this.opCoarsen(l)); if (l < L) ops.push(this.opBlockInv(l)); }
    ops.push(this.opCoarseFactor());
    return ops;
  }
  interpOp() { return this.dop('interp3', this.ek('interp', `
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> E: array<f32>;`, 'E[i] = Ei(PHI[i]);'), { 1: this.phi, 2: this.E }); }
  statsOps(X = this.v, R = this.r, base = SL.STATS) {
    return [
      ...this.opReduce('stats', { bindings: [{ name: 'F' }, { name: 'V' }, { name: 'R' }], expr: 'c0 = vec4f(F[i] * V[i], R[i] * V[i], R[i] * R[i], 0.0);' },
        [this.f, X, R], this.levels[0].ndof, [base, base + 1, base + 2]),
      ...this.opReduce('dobj', W.designReduce.objective, [this.phi], this.N, [base + 3, base + 4, base + 5], this.dpWords()),
    ];
  }
  async rebuild() { await this.submit([{ name: 'hier', ops: [this.interpOp(), ...this.hierarchyOps()] }], { read: false }); }
  async init(phi0 = this.o.phi0) {
    this.setPhi(new Float32Array(this.N).fill(phi0));
    this.device.queue.writeBuffer(this.v, 0, new Float32Array(this.levels[0].ndof));
    this.device.queue.writeBuffer(this.lin, 0, new Float32Array(this.N));
    await this.rebuild();
    await this.tightSolve(1e-6, 400);
    const r = await this.submit([{ name: 's', ops: this.statsOps() }]);
    this.Cref = r.S[SL.STATS];
    this.progs.clear();
    this.iter = 0;
    return this.Cref;
  }
  mmProgram() {
    let pr = this.progs.get('mm');
    if (pr) return pr;
    const o = this.o, N = this.N;
    const state = this.stateOps(o.stateSteps);
    const stats = [...this.statsOps(),
      this.dop('energy3', () => W.elemEnergyShader(this.helpers), { 1: this.v, 2: this.SE, 3: this.K0, 4: this.FR }),
      this.dop('mmprep3', this.ek('mmprep', `
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> SE: array<f32>;
@group(0) @binding(3) var<storage, read_write> AE: array<f32>;`, 'let e = Ei(PHI[i]); AE[i] = e * e * SE[i] * P.invcref;'), { 1: this.phi, 2: this.SE, 3: this.AE })];
    const design = [];
    const dw = [['u', this.nelx], ['u', this.nely], ['u', this.nelz], ['f', o.sdsW]];
    for (let t = 0; t < o.mmInner; t++) {
      const sb = SL.MM + 8 * t;
      design.push(this.dop('sds_grad3', () => W.sdsGradShader(this.helpers), { 1: this.phi, 2: this.AE, 4: this.dX }));
      let cur = this.dX, oth = this.dY;
      const blur = () => {
        for (let p = 0; p < o.sdsPasses; p++) for (let ax = 0; ax < 3; ax++) {
          design.push(this.op('diff3_' + ax, () => W.diff1dShader(ax), dw, { 1: cur, 2: oth }, N));
          [cur, oth] = [oth, cur];
        }
      };
      blur();
      const sw = this.dpWords(); sw[W.MV_WORD] = ['f', o.sdsTau];
      design.push(this.op('sds_scale3', this.ek('sdsscale', `
@group(0) @binding(1) var<storage, read> KG: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<f32>;`, `
  let v = KG[i]; let ce = PHI[i];
  let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 0.35);
  let h = P.gamn * dw / P.eps + abs(v) / max(P.mv, 1e-4) + 1e-30;
  Y[i] = -v / h;`), sw, { 1: cur, 2: oth, 3: this.phi }, N));
      [cur, oth] = [oth, cur];
      blur();
      design.push(this.dop('dladder3', this.ek('dladder', `
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> CAND: array<vec4f>;
@group(0) @binding(4) var<storage, read> S: array<f32>;`, `
  let s = vec4f(P.s0, P.s1, P.s2, P.s3) * S[126u];
  CAND[i] = clamp(vec4f(PHI[i]) + clamp(s * D[i], vec4f(-P.mv), vec4f(P.mv)), vec4f(0.0), vec4f(1.0));`), { 1: this.phi, 2: cur, 3: this.cand, 4: this.S }));
      design.push(...this.opReduce('mmeval', W.designReduce.mmEval, [this.phi, this.AE, this.cand, this.lin], N, [sb, sb + 1, sb + 2, sb + 3, sb + 4], this.dpWords()));
      design.push(this.dop('mmsel3', this.ek('mmsel', `
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> CAND: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;`, `
  let b = P.sbase;
  let m = vec4f(S[b], S[b + 1u], S[b + 2u], S[b + 3u]);
  var best = S[b + 4u]; var k = -1;
  let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
  if (ok) { for (var j = 0; j < 4; j++) { if (m[j] < best) { best = m[j]; k = j; } } }
  if (k >= 0) { PHI[i] = CAND[i][k]; }
  if (i == 0u) {
    S[b + 5u] = f32(k);
    let sc = S[126u];
    if (ok && k == 0) { S[126u] = min(sc * 2.0, P.smax); }
    if (ok && (k == 3 || k < 0)) { S[126u] = max(sc * 0.5, 1e-3); }
  }`), { 1: this.phi, 2: this.cand, 3: this.S }, sb));
      // local relaxation: cell-scale part of the descent that the smoothed SDS direction cannot represent
      for (let r = 0; r < o.relaxSteps; r++) {
        design.push(this.dop('relax3', () => W.relaxShader(this.helpers), { 1: this.phi, 2: this.AE, 3: this.lin, 4: this.phiR, 5: this.S }));
        design.push(this.vec('copy', this.phi, this.phiR, N));
      }
    }
    pr = { state, stats, design, update: [this.interpOp()], hier: this.hierarchyOps(), diag0: [this.opBlockInv(0), this.opBlockInv(1)] };
    this.progs.set('mm', pr);
    return pr;
  }
}
