// Fast 3D Penzler-Rumpf-Wirth phase-field topology optimization solver on WebGPU.
// Material model: quadratic volume cost (nun * phi^2), one-sided quadratic stiffness
// (emin + (e0 - emin) * max(phi, 0)^2), Modica-Mortola perimeter, unconstrained phi,
// and an optional prescribed solid load pad with save/restore on move.
// Solver: f32 Hadamard Q1 elasticity + Chebyshev geometric multigrid with rediscretized coarse
// pooling + 1-step PCG (with optional adaptive 2nd step), wide separable SDS blur, factored-delta
// MM line search, fused select+relax+interp(+poolE), indirect gate-skip & dobj fusion, and
// Z-paired f16 storage with power-of-2 dynamic scaling.
import * as WF from './wgsl3d_fast.js';
import { TopOpt3D, computeK0_3d, requestDevice3D, SL } from './topopt3d.js';
export { SL, computeK0_3d, requestDevice3D };

const SIGMA = Math.SQRT2 / 6;

// Exact upper bound on lambda_max(blockdiag_3x3(K0)^-1 K0) via 40 steps of power iteration on the 24x24 cube matrix.
function elementBlockLmax(K0) {
  const Binv = Array.from({ length: 8 }, (_, a) => {
    const o = 3 * a;
    const A = K0[o * 24 + o], B = K0[o * 24 + o + 1], C = K0[o * 24 + o + 2];
    const D = K0[(o + 1) * 24 + o + 1], E = K0[(o + 1) * 24 + o + 2], F = K0[(o + 2) * 24 + o + 2];
    const c00 = D * F - E * E, c01 = C * E - B * F, c02 = B * E - C * D;
    const det = A * c00 + B * c01 + C * c02;
    const c11 = A * F - C * C, c12 = B * C - A * E, c22 = A * D - B * B;
    return [c00 / det, c01 / det, c02 / det, c01 / det, c11 / det, c12 / det, c02 / det, c12 / det, c22 / det];
  });
  let v = new Float64Array(24);
  for (let i = 0; i < 24; i++) v[i] = Math.sin(1.7 * i + 0.3);
  let lam = 3.16;
  for (let it = 0; it < 40; it++) {
    const kv = new Float64Array(24);
    for (let i = 0; i < 24; i++) {
      let s = 0;
      for (let j = 0; j < 24; j++) s += K0[i * 24 + j] * v[j];
      kv[i] = s;
    }
    const w = new Float64Array(24);
    for (let a = 0; a < 8; a++) {
      const m = Binv[a], o = 3 * a;
      const x = kv[o], y = kv[o + 1], z = kv[o + 2];
      w[o] = m[0] * x + m[1] * y + m[2] * z;
      w[o + 1] = m[3] * x + m[4] * y + m[5] * z;
      w[o + 2] = m[6] * x + m[7] * y + m[8] * z;
    }
    let nrm = 0;
    for (let i = 0; i < 24; i++) nrm += w[i] * w[i];
    nrm = Math.sqrt(nrm);
    lam = nrm;
    for (let i = 0; i < 24; i++) v[i] = w[i] / nrm;
  }
  return lam;
}

export class TopOpt3DFast extends TopOpt3D {
  constructor(device, nelx, nely, nelz, opts = {}) {
    // Master preset for Z-paired f16 storage and kernel fusions (set f16Fast: false for all-f32)
    const f16Fast = opts.f16Fast ?? true;
    super(device, nelx, nely, nelz, {
      volPenalty: 36,   // quadratic volume penalty weight (nun * phi^2)
      eps: 0.95,        // Modica-Mortola interface parameter in cells (~2.8-cell interface)
      loadPad: 0,       // optional prescribed solid (phi = 1) pad thickness in cells at the load patch (0 = free phase)
      maxCoarse: 200,   // 4x2x2 coarsest level = 135 DOFs
      rebuildEvery: 1,  // rediscretized E pooling + 135-DOF Cholesky is < 0.5 ms -> rebuild every update
      chebDeg0: 1,      // 1-sweep block-Jacobi on L0
      chebDegC: 2,      // 2-sweep 4th-kind Chebyshev on coarse levels l >= 1
      cgCarry: true,    // exact CG conjugacy across closed-gate updates (zero extra V-cycles, resets when phi moves)
      // Fast design options
      mmInner: 1,
      relaxMode: 'jacobi',
      gateSkip: true,
      fuseDobj: true,
      adaptiveState: 2, // add a 2nd state step when the energy gate is closed (speeds load-move tracking)
      // Fusions & Z-paired f16 storage options (each independently toggleable for ablation)
      f16Fast,
      fuseJac0: f16Fast ? 'resid' : false, // false | 'resid' (fuse L0 jac0 into resid) | 'onfly' (zero-zTmp) | 'hybrid' (resid L0 + onfly coarse)
      fuseCgEnergy: f16Fast,               // fuse cgXpbyDot + energyDot with ping-pong pBufs
      fusePoolE: f16Fast,                  // fuse poolE(L0->L1) into selectRelaxInterp
      packMG: f16Fast,                     // Z-paired scaled f16 for coarse MG b_l, xA_l, xB_l (1 <= l < L)
      packL0Z: f16Fast,                    // Z-paired scaled f16 for L0 z (and zTmp if allocated)
      packL0R: false,                      // Z-paired scaled f16 for L0 r (default false: keep exact f32 residual & CG gate)
      packP: f16Fast,                      // Z-paired scaled f16 for CG search direction p
      packE: f16Fast,                      // Z-paired scaled f16 for E (0 <= l < L)
      packDesign: f16Fast,                 // Z-paired scaled f16 for blur temps dX, dY
      packAE: f16Fast,                     // Z-paired scaled sqrt(AE) in f16
      bz0: null,                           // optional override for L0 Z-tile depth (default 16)
      bzC0: null,                          // optional override for L0 restrict coarse Z-tile depth (default 8)
      ...opts,
    });
    this.lmaxElem = elementBlockLmax(this.K0host);
    const lm = this.lmaxElem;
    this.w1 = this.o.chebW0 ?? (0.56 * (3.160256 / lm));
    if (this.o.chebW2) {
      this.preW2 = this.o.chebW2;
    } else {
      const rho = 0.95 * lm;
      const x1 = (5 + Math.sqrt(5)) / 8;
      const x2 = (5 - Math.sqrt(5)) / 8;
      this.preW2 = [1 / (rho * x1), 1 / (rho * x2)];
    }
    this.postW2 = [this.preW2[1], this.preW2[0]];
  }

  get helpers() { return WF.DESIGN_HELPERS; }
  get useLoadPad() { return !!(this.o.loadPad > 0); }
  get usesDynScales() {
    const o = this.o;
    return !!(o.packMG || o.packL0Z || o.packL0R || o.packP);
  }
  get gScale() {
    const o = this.o;
    const nun = o.volPenalty / this.N;
    const gamn = o.gamma / (SIGMA * this.nely * this.nely);
    const ref = Math.max(2.0 * nun, gamn, 1e-20);
    return WF.pow2Floor(16.0 / ref);
  }
  get dScale() {
    return WF.pow2Floor(256.0 / Math.max(this.o.sdsTau, 1e-6));
  }
  dpWords(sbase = 0) {
    const o = this.o, s = o.mmSteps;
    return [['u', this.nelx], ['u', this.nely], ['u', this.nelz], ['u', this.N],
      ['f', o.emin], ['f', o.e0], ['f', o.volPenalty / this.N], ['f', o.gamma / (SIGMA * this.nely * this.nely)],
      ['f', o.eps], ['f', o.mmMove], ['u', sbase], ['f', s[0]],
      ['f', s[1]], ['f', s[2]], ['f', s[3]], ...this.gateWords(), ['u', 0]];
  }
  setParams(p) {
    super.setParams(p);
    if ('loadPad' in p) this.updateLoadPad();
  }
  // volFrac is mean(phi^2) (quadratic volume cost); phiMean is mean(phi)
  objFromS(S, base = SL.STATS) {
    if (this.useRibbonLoad && S[SL.FF] > 0) this.fNorm = Math.sqrt(S[SL.FF]);
    const st = super.objFromS(S, base);
    st.phiMean = S[base + 6] / this.N;
    return st;
  }

  // ------------------------------------------------------------------ infra override (3D + indirect dispatch)
  encode(enc, phases) {
    for (const ph of phases) {
      const desc = {};
      if (this.timing && this.qset && this.qn + 2 <= this.qcap) {
        desc.timestampWrites = { querySet: this.qset, beginningOfPassWriteIndex: this.qn, endOfPassWriteIndex: this.qn + 1 };
        this.qnames.push(ph.name); this.qn += 2;
      }
      const pass = enc.beginComputePass(desc);
      for (const o of ph.ops) {
        if (!o) continue;
        pass.setPipeline(o.pipeline);
        pass.setBindGroup(0, o.bindGroup);
        if (o.indirect) pass.dispatchWorkgroupsIndirect(o.indirect.buf, o.indirect.offset);
        else pass.dispatchWorkgroups(o.wx, o.wy, o.wz || 1);
      }
      pass.end();
    }
  }

  op3D(key, codeFn, words, binds, gx, gy, gz, extraUniforms = null) {
    const bk = Object.entries(binds).map(([k, b]) => k + ':' + this.id(b)).join(',');
    const ek = extraUniforms ? '|' + Object.entries(extraUniforms).map(([k, b]) => 'u' + k + ':' + this.id(b)).join(',') : '';
    const wk = words.map(w => w[1]).join(',');
    const okey = `${key}|${bk}${ek}|${wk}|${gx},${gy},${gz}`;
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
    const toRes = b => ('size' in b ? { buffer: b } : b);
    for (const [k, b] of Object.entries(binds)) entries.push({ binding: +k, resource: toRes(b) });
    if (extraUniforms) {
      for (const [k, b] of Object.entries(extraUniforms)) entries.push({ binding: +k, resource: toRes(b) });
    }
    const bindGroup = this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    o = { pipeline, bindGroup, wx: gx, wy: gy, wz: gz, key };
    this.ops.set(okey, o);
    return o;
  }

  // ------------------------------------------------------------------ setup
  buildLevels() {
    this.nelz = this.o.nelz;
    this.levels = [];
    let nex = this.nelx, ney = this.nely, nez = this.nelz;
    let l = 0;
    for (;;) {
      const nnx = nex + 1, nny = ney + 1, nnz = nez + 1;
      const nn = nnx * nny * nnz;
      const stride = Math.ceil(nnx / 16) * 16;
      const nPlane = stride * nny * nnz;
      const nnzP = Math.ceil(nnz / 2);
      const nPlaneP = stride * nny * nnzP;
      const maskStride = Math.ceil(nnx / 8);
      const maskWords = maskStride * nny * nnz;
      const ne = nex * ney * nez;
      const neP = nex * ney * (nez >> 1);
      const bz = (l === 0 && this.o.bz0) ? this.o.bz0 : (nez >= 64 ? 16 : 4);
      const bzC = (l === 0 && this.o.bzC0) ? this.o.bzC0 : (l === 0 && this.o.f16Fast && nez >= 128 ? 16 : ((nez / 2) >= 32 ? 8 : 4));
      const eScale = WF.pow2Floor(2048.0 / Math.max(this.o.e0 * (1 << l), 1e-30));
      this.levels.push({
        l, nex, ney, nez, nnx, nny, nnz,
        nn, ndof: 3 * nn, ne, neP,
        stride, nPlane, nVec: 3 * nPlane,
        nnzP, nPlaneP, nVecP: 3 * nPlaneP,
        maskStride, maskWords,
        bz, bzC, eScale, bScaleMul: 2 ** (-l),
        kind: 0,
      });
      if (3 * nn <= this.o.maxCoarse || nex % 2 || ney % 2 || nez % 2) break;
      nex /= 2; ney /= 2; nez /= 2; l++;
    }
    const c = this.levels.at(-1);
    if (c.ndof > 1024) throw new Error(`coarsest level too large (${c.nex}x${c.ney}x${c.nez}); use sizes divisible by powers of 2`);
    if (this.levels.length < 2) throw new Error('need at least two levels');
  }

  alloc() {
    const F = 4;
    const o = this.o;
    this.N = this.nelx * this.nely * this.nelz;
    const N = this.N;
    const lv0 = this.levels[0];
    const L = this.levels.length - 1;
    this.aeScale = WF.pow2Floor(8.0 * Math.sqrt(N));

    // Level-0 SoA displacement (ALWAYS f32!) & PCG vectors
    this.vBufs = [this.buf(lv0.nVec * F), this.buf(lv0.nVec * F)];
    this.vIdx = 0;
    this.v = this.vBufs[0];
    this.r = this.buf((o.packL0R ? lv0.nVecP : lv0.nVec) * F);
    this.z = this.buf((o.packL0Z ? lv0.nVecP : lv0.nVec) * F);
    const needZTmp = !(o.fuseJac0 === 'onfly' && o.chebDeg0 === 1);
    this.zTmp = needZTmp ? this.buf((o.packL0Z ? lv0.nVecP : lv0.nVec) * F) : null;
    const pWords = o.packP ? lv0.nVecP : lv0.nVec;
    if (o.fuseCgEnergy) {
      this.pBufs = [this.buf(pWords * F), this.buf(pWords * F)];
      this.p = this.pBufs[0];
    } else {
      this.p = this.buf(pWords * F);
      this.pBufs = [this.p, this.p];
    }
    this.f = this.buf(16);
    this.loadU = this.device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.padU = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.padU, 0, new Uint32Array(8));
    this.padMoveU = this.device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.padSave = null; this.padPrev = null;
    this.useRegions = false; this.useRibbonLoad = false;
    this.regMask = null; this.phiSave = null; this.regU = null;
    this.loadTex = null; this.loadTexView = null;
    this._lastPrims = null; this._lastTotalF = 1; this._lastRibbonLoad = false;

    this.E = this.buf((o.packE ? lv0.neP : N) * F);
    const K0 = computeK0_3d(o.nu);
    this.K0host = K0;
    this.K0 = this.buf(576 * F);
    this.device.queue.writeBuffer(this.K0, 0, Float32Array.from(K0));

    this.levels.forEach((lv, l) => {
      lv.MASK = this.buf(lv.maskWords * 4);
      lv.f16E = !!(o.packE && l < L);
      lv.f16B = (l === 0) ? !!o.packL0R : !!(o.packMG && l < L);
      lv.f16X = (l === 0) ? !!o.packL0Z : !!(o.packMG && l < L);
      if (l === 0) {
        lv.E = this.E;
      } else {
        lv.E = this.buf((lv.f16E ? lv.neP : lv.ne) * F);
        const vWords = lv.f16X ? lv.nVecP : lv.nVec;
        lv.b = this.buf((lv.f16B ? lv.nVecP : lv.nVec) * F);
        lv.xA = this.buf(vWords * F);
        if (l < L) lv.xB = this.buf(vWords * F);
      }
    });
    this.FR = lv0.MASK;

    const c = this.levels[L];
    const tri = (c.ndof * (c.ndof + 1)) / 2;
    this.Ltri = this.buf(tri * F);

    // Design buffers: phi ALWAYS stays f32 (renderer compatibility + exact MM monotonicity)
    this.phi = this.buf(N * F);
    const aeWords = o.packAE ? lv0.neP : N;
    const desWords = o.packDesign ? lv0.neP : N;
    this.AE = this.buf(aeWords * F);
    this.dX = this.buf(desWords * F);
    this.dY = this.buf(desWords * F);
    this.phiR = o.relaxMode === 'jacobi' ? this.buf(N * F) : null;

    // Reductions, indirect dispatch & scalar slots
    this.maxParts = 1024;
    this.PART = this.buf(this.maxParts * 32);
    const wgNode = Math.ceil(lv0.nnx / 15) * Math.ceil(lv0.nny / 15) * Math.ceil(lv0.nnz / Math.min(lv0.bz, 16));
    const wgElem = Math.ceil(lv0.nex / 16) * Math.ceil(lv0.ney / 16) * Math.ceil(lv0.nez / Math.min(lv0.bz, 16));
    const wgGradX = Math.ceil(lv0.nex / 256) * lv0.ney * Math.ceil(lv0.nez / Math.min(lv0.bz, 16));
    this.PART_BIG = this.buf(Math.max(1024, wgNode, wgElem, wgGradX) * 16);
    this.maxIndSlots = 128;
    this.indBuf = this.buf(this.maxIndSlots * 16, GPUBufferUsage.INDIRECT);
    this.S = this.buf(SL.NSLOTS * F);
    this.device.queue.writeBuffer(this.S, SL.SCALE * 4, new Float32Array([1]));
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.DOBJ_DIRTY * 4, new Float32Array([1, 0]));
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.SC_R_CUR * 4, new Float32Array([1, 1, 1, 1, 1, 1, 1]));
    this.Srb = this.device.createBuffer({ size: SL.NSLOTS * F, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  }

  packMask(fr, lv) {
    const out = new Uint32Array(lv.maskWords);
    const { nnx, nny, nnz, maskStride } = lv;
    for (let iz = 0; iz < nnz; iz++) {
      for (let iy = 0; iy < nny; iy++) {
        const rowBase = (iz * nny + iy) * maskStride;
        const nRow = (iz * nny + iy) * nnx;
        for (let ix = 0; ix < nnx; ix++) {
          const n = nRow + ix;
          const bits = (fr[3 * n] > 0.5 ? 1 : 0) | (fr[3 * n + 1] > 0.5 ? 2 : 0) | (fr[3 * n + 2] > 0.5 ? 4 : 0);
          out[rowBase + (ix >> 3)] |= (bits << ((ix & 7) * 4));
        }
      }
    }
    return out;
  }

  setScene(scene) {
    this.scene = scene;
    const lv0 = this.levels[0];
    const { nnx: nx, nny: ny, nnz: nz } = lv0;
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
    let prev = fr;
    this.device.queue.writeBuffer(lv0.MASK, 0, this.packMask(fr, lv0));
    for (let l = 1; l < this.levels.length; l++) {
      const c = this.levels[l], f = this.levels[l - 1];
      const cx = c.nnx, cy = c.nny, cz = c.nnz, fx = f.nnx, fy = f.nny;
      const m = new Float32Array(c.ndof);
      for (let K = 0; K < cz; K++) for (let J = 0; J < cy; J++) for (let I = 0; I < cx; I++) {
        const nc = (K * cy + J) * cx + I, nf = (2 * K * fy + 2 * J) * fx + 2 * I;
        for (let d = 0; d < 3; d++) m[3 * nc + d] = prev[3 * nf + d];
      }
      this.device.queue.writeBuffer(c.MASK, 0, this.packMask(m, c));
      prev = m;
    }
    this.device.queue.writeBuffer(this.S, (SL.STATE + 48) * 4, new Float32Array([1, 0, 0]));
    this.device.queue.writeBuffer(this.S, SL.SCALE * 4, new Float32Array([1]));
  }

  initDynScalesFromFy(fy) {
    const absFy = Math.max(Math.abs(fy), 1e-20);
    const scR0 = WF.pow2Floor(Math.min(1e16, Math.max(1e-16, 4.0 / absFy)));
    const scZ0 = WF.pow2Floor(Math.min(1e16, Math.max(1e-16, 4.0 / (absFy * 16.0))));
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.SC_R_CUR * 4, new Float32Array([scR0, scZ0, scZ0, scR0, scZ0, scR0, scZ0]));
  }

  setPatchLoad({ cx, cy, cz, w, wz, F }) {
    if (this.useRibbonLoad) { this.useRibbonLoad = false; this.progs.clear(); }
    const nx = this.nelx + 1, ny = this.nely + 1, nz = this.nelz + 1;
    const iy = Math.min(ny - 1, Math.max(0, Math.round(cy * this.nely)));
    const hw = w * this.nelx / 2;
    const cl = (v, n) => Math.min(n - 1, Math.max(0, v));
    const ix0 = cl(Math.round(cx * this.nelx - hw), nx), ix1 = cl(Math.max(ix0, Math.round(cx * this.nelx + hw)), nx);
    const hz = wz !== undefined ? wz * this.nelz / 2 : hw;
    const iz0 = cl(Math.round(cz * this.nelz - hz), nz), iz1 = cl(Math.max(iz0, Math.round(cz * this.nelz + hz)), nz);
    const cnt = (ix1 - ix0 + 1) * (iz1 - iz0 + 1), fy = -F / cnt;
    this.lastFy = fy;
    let ff = 0;
    for (let iz = iz0; iz <= iz1; iz++) for (let ix = ix0; ix <= ix1; ix++) {
      ff += this.frHost[3 * ((iz * ny + iy) * nx + ix) + 1] * fy * fy;
    }
    this.fNorm = Math.sqrt(ff);
    const ab = new ArrayBuffer(48), dv = new DataView(ab);
    [nx, ny, nz, iy, ix0, ix1, iz0, iz1].forEach((v, i) => dv.setUint32(i * 4, v, true));
    dv.setFloat32(32, fy, true);
    this.device.queue.writeBuffer(this.loadU, 0, new Uint8Array(ab));
    this.device.queue.writeBuffer(this.S, SL.FF * 4, new Float32Array([ff]));
    this.device.queue.writeBuffer(this.S, (SL.STATE + 48) * 4, new Float32Array([1, 0, 0]));
    this.device.queue.writeBuffer(this.S, SL.SCALE * 4, new Float32Array([1]));
    this.initDynScalesFromFy(fy);
    this.patch = { ix0, ix1, iy, iz0, iz1 };
    this.updateLoadPad();
    if (this.useLoadPad && this.iter > 0) {
      const enc = this.device.createCommandEncoder();
      this.encode(enc, [{ name: 'pad', ops: [...this.opMovePad(), this.interpOp(), ...this.hierarchyOps()] }]);
      this.device.queue.submit([enc.finish()]);
      this.device.queue.writeBuffer(this.S, WF.SL_FAST.DOBJ_DIRTY * 4, new Float32Array([1]));
    }
    return null;
  }
  updateLoadPad() {
    const pad = Math.max(0, Math.round(this.o.loadPad || 0));
    if (!pad || !this.patch) {
      this.padBox = null;
      this.device.queue.writeBuffer(this.padU, 0, new Uint32Array(8));
      return;
    }
    const { ix0, ix1, iy, iz0, iz1 } = this.patch;
    const x0 = Math.min(ix0, this.nelx - 1);
    const x1 = Math.max(x0, Math.min(ix1 - 1, this.nelx - 1));
    const z0 = Math.min(iz0, this.nelz - 1);
    const z1 = Math.max(z0, Math.min(iz1 - 1, this.nelz - 1));
    let y0, y1;
    if (iy >= this.nely) { y1 = this.nely - 1; y0 = Math.max(0, this.nely - pad); }
    else if (iy <= 0) { y0 = 0; y1 = Math.min(this.nely - 1, pad - 1); }
    else {
      y0 = Math.max(0, iy - Math.ceil(pad / 2));
      y1 = Math.min(this.nely - 1, y0 + pad - 1);
      y0 = Math.max(0, y1 - pad + 1);
    }
    this.padBox = { x0, x1, y0, y1, z0, z1 };
    this.device.queue.writeBuffer(this.padU, 0, new Uint32Array([x0, x1, y0, y1, z0, z1, 1, 0]));
  }
  // restore the design under the previous pad, save the design under the new one and make it solid (see padMoveShader)
  opMovePad() {
    const pad = Math.max(1, Math.round(this.o.loadPad || 0));
    const cap = this.nelx * this.nelz * pad;
    if (!this.padSave || this.padSaveCap < cap) { this.padSave?.destroy(); this.padSave = this.buf(cap * 4); this.padSaveCap = cap; }
    const box = b => b ? [b.x0, b.x1, b.y0, b.y1, b.z0, b.z1, 1, 0] : [0, 0, 0, 0, 0, 0, 0, 0];
    this.device.queue.writeBuffer(this.padMoveU, 0, new Uint32Array([...box(this.padPrev), ...box(this.padBox)]));
    this.padPrev = this.padBox ? { ...this.padBox } : null;
    const nwg = Math.max(1, Math.ceil(cap / 256)), wx = Math.min(nwg, 32768), wy = Math.ceil(nwg / wx);
    return ['restore', 'save'].map(m => this.op3D(`f3_padmove_${m}`, () => WF.padMoveShader(m),
      this.dpWords(), { 1: this.phi, 2: this.padSave }, wx, wy, 1, { 9: this.padMoveU }));
  }

  // ------------------------------------------------------------------ generalized primitive regions + distributed ribbon load
  clearRegions() {
    if (this.useRegions || this.useRibbonLoad) {
      this.useRegions = false;
      this.useRibbonLoad = false;
      this._lastPrims = null;
      this.progs.clear();
    }
  }
  _ensureRegionBuffers(needRibbonLoad) {
    if (!this.regMask) {
      this.regMask = this.buf((this.N >> 4) * 4);
      this.phiSave = this.buf(this.N * 4);
      this.regU = this.device.createBuffer({ size: 64 + WF.MAX_PRIMS * 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this._regAB = new ArrayBuffer(64 + WF.MAX_PRIMS * 48);
    }
    if (needRibbonLoad && !this.loadTex) {
      const lv0 = this.levels[0];
      this.loadTex = this.device.createTexture({
        size: [lv0.nnx, lv0.nnz],
        format: 'r32uint',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
      });
      this.loadTexView = this.loadTex.createView();
    }
  }
  opRegU(key, codeFn, ubuf, binds, gx, gy, gz = 1) {
    const bk = Object.entries(binds).map(([k, b]) => k + ':' + this.id(b)).join(',');
    const okey = `${key}|U${this.id(ubuf)}|${bk}|${gx},${gy},${gz}`;
    let o = this.ops.get(okey);
    if (o) return o;
    const pipeline = this.pipe(key, codeFn);
    const toRes = b => ('size' in b ? { buffer: b } : b);
    const entries = [{ binding: 0, resource: { buffer: ubuf } }];
    for (const [k, b] of Object.entries(binds)) entries.push({ binding: +k, resource: toRes(b) });
    o = { pipeline, bindGroup: this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }), wx: gx, wy: gy, wz: gz, key };
    this.ops.set(okey, o);
    return o;
  }
  _writeRegionUniforms(prims, { initOnly = false, ribbonLoad = false, totalF = 1.0 } = {}) {
    const h = 1 / this.nely;
    const count = Math.min(prims.length, WF.MAX_PRIMS);
    const dv = new DataView(this._regAB);
    new Uint32Array(this._regAB, 0, 16).fill(0);
    let gMinX = 1e9, gMinY = 1e9, gMinZ = 1e9, gMaxX = -1e9, gMaxY = -1e9, gMaxZ = -1e9;
    const lv0 = this.levels[0];
    let lix0 = lv0.nnx, lix1 = 0, liy0 = lv0.nny, liy1 = 0, liz0 = lv0.nnz, liz1 = 0, hasLoaded = false;
    const cl = (v, n) => Math.min(n - 1, Math.max(0, v));

    for (let k = 0; k < count; k++) {
      const pr = prims[k];
      const off = 64 + k * 48;
      const a = pr.a, b = pr.b || pr.a;
      const r = pr.r || 0, t = pr.t || 0;
      dv.setFloat32(off + 0, a[0], true); dv.setFloat32(off + 4, a[1], true); dv.setFloat32(off + 8, a[2], true); dv.setFloat32(off + 12, r, true);
      dv.setFloat32(off + 16, b[0], true); dv.setFloat32(off + 20, b[1], true); dv.setFloat32(off + 24, b[2], true); dv.setFloat32(off + 28, t, true);
      const hrCells = pr.kind === 2 && pr.headroom > 0 ? Math.min(65535, Math.max(0, Math.round(pr.headroom / h))) : 0;
      const hrFracU = pr.kind === 2 && pr.headroomWidthFrac > 0 ? Math.min(65535, Math.max(1, Math.round(pr.headroomWidthFrac * 1000))) : 0;
      const extra = hrCells > 0 ? ((hrFracU << 16) | hrCells) >>> 0 : 0;
      dv.setUint32(off + 32, pr.kind, true); dv.setUint32(off + 36, pr.role, true); dv.setUint32(off + 40, pr.flags || 0, true); dv.setUint32(off + 44, extra, true);

      let x0, y0, z0, x1, y1, z1;
      if (pr.kind === 1) { // box
        x0 = Math.min(a[0], b[0]); y0 = Math.min(a[1], b[1]); z0 = Math.min(a[2], b[2]);
        x1 = Math.max(a[0], b[0]); y1 = Math.max(a[1], b[1]); z1 = Math.max(a[2], b[2]);
      } else if (pr.kind === 2) { // ribbon segment
        const hrMul = hrCells > 0 && hrFracU > 0 ? Math.max(1, hrFracU * 0.001) : 1;
        const pad = r * hrMul + h;
        x0 = Math.min(a[0], b[0]) - pad; x1 = Math.max(a[0], b[0]) + pad;
        z0 = Math.min(a[2], b[2]) - pad; z1 = Math.max(a[2], b[2]) + pad;
        y0 = Math.min(a[1], b[1]) - t - 2 * h; y1 = Math.max(a[1], b[1]) + (hrCells + 2) * h;
        if (ribbonLoad && ((pr.flags || 0) & 1)) {
          hasLoaded = true;
          const thickC = Math.max(1, Math.round(t / h));
          lix0 = Math.min(lix0, cl(Math.floor(x0 / h) - 1, lv0.nnx));
          lix1 = Math.max(lix1, cl(Math.ceil(x1 / h) + 1, lv0.nnx));
          liy0 = Math.min(liy0, cl(Math.floor(Math.min(a[1], b[1]) / h) - 2, lv0.nny));
          liy1 = Math.max(liy1, cl(Math.max(Math.ceil(Math.max(a[1], b[1]) / h) + 2, thickC + 1), lv0.nny));
          liz0 = Math.min(liz0, cl(Math.floor(z0 / h) - 1, lv0.nnz));
          liz1 = Math.max(liz1, cl(Math.ceil(z1 / h) + 1, lv0.nnz));
        }
      } else if (pr.kind === 3) { // capsule
        x0 = Math.min(a[0], b[0]) - r; x1 = Math.max(a[0], b[0]) + r;
        y0 = Math.min(a[1], b[1]) - r; y1 = Math.max(a[1], b[1]) + r;
        z0 = Math.min(a[2], b[2]) - r; z1 = Math.max(a[2], b[2]) + r;
      } else { // sphere
        x0 = a[0] - r; x1 = a[0] + r; y0 = a[1] - r; y1 = a[1] + r; z0 = a[2] - r; z1 = a[2] + r;
      }
      if (x0 < gMinX) gMinX = x0; if (y0 < gMinY) gMinY = y0; if (z0 < gMinZ) gMinZ = z0;
      if (x1 > gMaxX) gMaxX = x1; if (y1 > gMaxY) gMaxY = y1; if (z1 > gMaxZ) gMaxZ = z1;
    }
    if (count === 0) { gMinX = gMinY = gMinZ = 1; gMaxX = gMaxY = gMaxZ = 0; }
    else { gMinX -= 2 * h; gMinY -= 2 * h; gMinZ -= 2 * h; gMaxX += 2 * h; gMaxY += 2 * h; gMaxZ += 2 * h; }

    dv.setUint32(0, this.nelx, true); dv.setUint32(4, this.nely, true); dv.setUint32(8, this.nelz, true); dv.setUint32(12, count, true);
    dv.setFloat32(16, h, true); dv.setUint32(20, initOnly ? 1 : 0, true); dv.setUint32(24, lv0.nnx, true); dv.setUint32(28, lv0.nny, true);
    dv.setFloat32(32, gMinX, true); dv.setFloat32(36, gMinY, true); dv.setFloat32(40, gMinZ, true); dv.setFloat32(44, lv0.nnz, true);
    dv.setFloat32(48, gMaxX, true); dv.setFloat32(52, gMaxY, true); dv.setFloat32(56, gMaxZ, true); dv.setFloat32(60, totalF, true);
    this.device.queue.writeBuffer(this.regU, 0, new Uint8Array(this._regAB, 0, 64 + count * 48));

    if (ribbonLoad) {
      const ab = new ArrayBuffer(48), ldv = new DataView(ab);
      if (!hasLoaded) { lix0 = 1; lix1 = 0; liy0 = 1; liy1 = 0; liz0 = 1; liz1 = 0; }
      [lv0.nnx, lv0.nny, lv0.nnz, liy0, lix0, lix1, liz0, liz1].forEach((v, i) => ldv.setUint32(i * 4, v, true));
      ldv.setFloat32(32, 0, true);
      ldv.setUint32(36, liy1, true);
      this.device.queue.writeBuffer(this.loadU, 0, new Uint8Array(ab));
    }
  }
  opRegionUpdate() {
    const totalW = (this.nelx >> 4) * this.nely * this.nelz;
    const nwg = Math.max(1, Math.ceil(totalW / 256)), wx = Math.min(nwg, 32768), wy = Math.ceil(nwg / wx);
    return this.opRegU('f3_regupd', WF.regionUpdateShader, this.regU,
      { 1: this.phi, 2: this.phiSave, 3: this.regMask }, wx, wy, 1);
  }
  opRibbonLoadOps(totalF = 1.0, scaleMode = 1) {
    const lv0 = this.levels[0];
    const gx = Math.ceil(lv0.nnx / 16), gz = Math.ceil(lv0.nnz / 16);
    const p1 = this.opRegU('f3_loadmap', WF.buildLoadMapShader, this.regU,
      { 1: lv0.MASK, 2: this.loadTexView, 3: this.PART_BIG }, gx, gz, 1);
    const p2 = this.op3D('f3_finload', WF.finalizeLoadShader,
      [['u', gx * gz], ['u', scaleMode], ['f', totalF], ['u', 0]],
      { 1: this.PART_BIG, 2: this.S }, 1, 1, 1);
    return [p1, p2];
  }
  // Set prescribed solid/void primitives and optional distributed top-surface ribbon load.
  // Pass `encode` (GPUCommandEncoder) to fuse into a frame command buffer with zero extra submit.
  setPrimitives(prims, { ribbonLoad = true, totalF = 1.0, encode = null, initOnly = false, rebuild = true, scaleMode = null } = {}) {
    this._ensureRegionBuffers(ribbonLoad);
    const prevReg = this.useRegions, prevRib = this.useRibbonLoad;
    this.useRegions = true;
    this.useRibbonLoad = !!ribbonLoad;
    if (prevReg !== this.useRegions || prevRib !== this.useRibbonLoad) this.progs.clear();
    this._lastPrims = prims;
    this._lastTotalF = totalF;
    this._lastRibbonLoad = !!ribbonLoad;
    this._writeRegionUniforms(prims, { initOnly, ribbonLoad, totalF });

    const shouldRun = !!encode || this.iter > 0 || initOnly;
    if (!shouldRun) return;
    const sm = scaleMode !== null ? scaleMode : (initOnly ? 1 : 2);
    const ops = [this.opRegionUpdate()];
    if (ribbonLoad) ops.push(...this.opRibbonLoadOps(totalF, sm));
    if (rebuild && !initOnly && (!!encode || this.iter > 0)) ops.push(this.interpOp(), ...this.hierarchyOps());
    if (encode) {
      this.encode(encode, [{ name: 'ctrl', ops }]);
    } else {
      const enc = this.device.createCommandEncoder();
      this.encode(enc, [{ name: 'ctrl', ops }]);
      this.device.queue.submit([enc.finish()]);
    }
    if (!ribbonLoad) {
      this.device.queue.writeBuffer(this.S, WF.SL_FAST.DOBJ_DIRTY * 4, new Float32Array([1]));
    }
  }
  loadOps(load) { this.setPatchLoad(load); return []; }
  setPhi(arr) {
    super.setPhi(arr);
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.DOBJ_DIRTY * 4, new Float32Array([1]));
  }

  packSoA(aos, l = 0) {
    const lv = this.levels[l];
    const out = new Float32Array(lv.nVec);
    const { nnx, nny, nnz, stride, nPlane } = lv;
    for (let iz = 0; iz < nnz; iz++) for (let iy = 0; iy < nny; iy++) {
      const sRow = (iz * nny + iy) * stride;
      const nRow = (iz * nny + iy) * nnx;
      for (let ix = 0; ix < nnx; ix++) {
        const n3 = 3 * (nRow + ix);
        const si = sRow + ix;
        out[si] = aos[n3];
        out[si + nPlane] = aos[n3 + 1];
        out[si + 2 * nPlane] = aos[n3 + 2];
      }
    }
    return out;
  }
  unpackSoA(soa, l = 0) {
    const lv = this.levels[l];
    const out = new Float32Array(lv.ndof);
    const { nnx, nny, nnz, stride, nPlane } = lv;
    for (let iz = 0; iz < nnz; iz++) for (let iy = 0; iy < nny; iy++) {
      const sRow = (iz * nny + iy) * stride;
      const nRow = (iz * nny + iy) * nnx;
      for (let ix = 0; ix < nnx; ix++) {
        const n3 = 3 * (nRow + ix);
        const si = sRow + ix;
        out[n3] = soa[si];
        out[n3 + 1] = soa[si + nPlane];
        out[n3 + 2] = soa[si + 2 * nPlane];
      }
    }
    return out;
  }
  async readState() {
    const soa = await this.readBuffer(this.v, this.levels[0].nVec * 4);
    return this.unpackSoA(soa, 0);
  }

  // ------------------------------------------------------------------ op builders
  gridWords(lv) {
    return [['u', lv.nex], ['u', lv.ney], ['u', lv.nez], ['u', lv.nnx],
      ['u', lv.nny], ['u', lv.nnz], ['u', lv.stride], ['u', lv.nPlane]];
  }

  opMat(l, mode, X, Y, B = null, {
    f16X = false, f16Y = null, f16B = null,
    scXSlot = WF.SL_FAST.SC_P_IN, scYSlot = WF.SL_FAST.SC_R_CUR,
    zTmpOut = null, omega0 = 0,
  } = {}) {
    const lv = this.levels[l];
    const analyticLoad = (mode === 'resid' && l === 0 && B === this.f);
    const ribbonLoad = analyticLoad && !!this.useRibbonLoad;
    const doJac0 = (mode === 'resid' && !!zTmpOut);
    const yF16 = f16Y !== null ? f16Y : (mode === 'resid' && Y === this.r && !!this.o.packL0R);
    const bF16 = f16B !== null ? f16B : (mode === 'resid' && !analyticLoad && lv.f16B);
    const zF16 = doJac0 && lv.f16X;
    const usesS = f16X || yF16 || (mode === 'resid' && !analyticLoad && bF16) || zF16 || ribbonLoad;
    const binds = { 1: X, 2: Y, 4: lv.E, 5: lv.MASK };
    if (mode === 'resid' && !analyticLoad) binds[3] = B;
    if (usesS) binds[6] = this.S;
    if (doJac0) binds[7] = zTmpOut;
    const extraU = analyticLoad ? (ribbonLoad ? { 9: this.loadU, 10: this.loadTexView } : { 9: this.loadU }) : null;
    const gx = Math.ceil(lv.nnx / 15), gy = Math.ceil(lv.nny / 15), gz = Math.ceil(lv.nnz / lv.bz);
    const words = [...this.gridWords(lv), ['f', omega0], ['u', 0], ['u', 0], ['u', 0]];
    const key = `f3_${mode}_${analyticLoad ? (ribbonLoad ? 'RL' : 'L') : 'B'}_j${doJac0 ? 1 : 0}_x${f16X ? 1 : 0}_y${yF16 ? 1 : 0}_b${bF16 ? 1 : 0}_z${zF16 ? 1 : 0}_e${lv.f16E ? 1 : 0}_s${scXSlot}_${scYSlot}_bz${lv.bz}_es${lv.eScale}_nu${this.o.nu}`;
    return this.op3D(key, () => WF.matvecResidShader(this.o.nu, {
      mode, analyticLoad, ribbonLoad, doJac0, bz: lv.bz,
      f16X, f16Y: yF16, f16B: bF16, f16Z: zF16, f16E: lv.f16E, eScale: lv.eScale,
      scXSlot, scYSlot, bScaleMul: lv.bScaleMul,
    }), words, binds, gx, gy, gz, extraU);
  }

  opJac0(l, B, Y, omega) {
    const lv = this.levels[l];
    const f16B = lv.f16B, f16Y = lv.f16X, f16E = lv.f16E;
    const usesPairZ = f16B || f16Y;
    const words = [...this.gridWords(lv), ['f', omega], ['u', 0], ['u', 0], ['u', 0], ['f', 0], ['u', 0], ['u', 0], ['u', 0]];
    const binds = { 1: B, 2: lv.E, 3: lv.MASK, 4: Y };
    if (usesPairZ) binds[5] = this.S;
    const gx = Math.ceil(lv.nnx / 16), gy = Math.ceil(lv.nny / 16), gz = usesPairZ ? lv.nnzP : lv.nnz;
    const key = `f3_jac0_b${f16B ? 1 : 0}_y${f16Y ? 1 : 0}_e${f16E ? 1 : 0}_l${l}_nu${this.o.nu}`;
    return this.op3D(key, () => WF.jac0Shader(this.o.nu, {
      f16B, f16Y, f16E, eScale: lv.eScale, bScaleMul: lv.bScaleMul,
    }), words, binds, gx, gy, gz);
  }

  opBlkJacobi(l, X, B, Y, omega, {
    xc = null, doDotRZ = false, sRZ = -1, sRR = -1,
    fromZero = false, omega0 = 0, updateScales = false,
  } = {}) {
    const lv = this.levels[l];
    const doProlong = !!xc;
    const lc = doProlong ? this.levels[l + 1] : null;
    const f16X = !fromZero && lv.f16X;
    const f16B = lv.f16B;
    const f16Y = lv.f16X;
    const f16XC = doProlong && lc.f16X;
    const f16E = lv.f16E;
    const usesS = f16X || f16B || f16Y || f16XC;
    const words = [
      ...this.gridWords(lv),
      ['f', omega],
      ['u', lc ? lc.nny : 0], ['u', lc ? lc.stride : 0], ['u', lc ? lc.nPlane : 0],
      ['f', omega0], ['u', lc ? lc.nnz : 0], ['u', 0], ['u', 0],
    ];
    const binds = { 2: B, 3: lv.E, 4: lv.MASK, 5: Y };
    if (!fromZero) binds[1] = X;
    if (doProlong) binds[6] = xc;
    if (doDotRZ) binds[7] = this.PART_BIG;
    if (usesS) binds[8] = this.S;
    const gx = Math.ceil(lv.nnx / 15), gy = Math.ceil(lv.nny / 15), gz = Math.ceil(lv.nnz / lv.bz);
    const key = `f3_bjac_${fromZero ? 'Z' : 'X'}_${doProlong ? 'P' : 'N'}_${doDotRZ ? 'D' : 'N'}_f${f16X ? 1 : 0}${f16B ? 1 : 0}${f16Y ? 1 : 0}${f16XC ? 1 : 0}${f16E ? 1 : 0}_l${l}_bz${lv.bz}_nu${this.o.nu}`;
    const mainOp = this.op3D(key, () => WF.blkJacobiProlongShader(this.o.nu, {
      doProlong, doDotRZ, fromZero, bz: lv.bz,
      f16X, f16B, f16Y, f16XC, f16E, eScale: lv.eScale, bScaleMul: lv.bScaleMul,
    }), words, binds, gx, gy, gz);
    if (!doDotRZ) return [mainOp];
    const finOp = this.opReduceFinalVcycle(gx * gy * gz, sRZ, sRR, updateScales);
    return [mainOp, finOp];
  }

  opResidRestrict(lf, X, B, BC, { fromZero = false, omega0 = 0 } = {}) {
    const f = this.levels[lf], c = this.levels[lf + 1];
    const f16X = !fromZero && f.f16X;
    const f16B = f.f16B;
    const f16BC = c.f16B;
    const f16E = f.f16E;
    const usesS = f16X || f16B || f16BC;
    const words = [
      ...this.gridWords(f),
      ['u', c.nnx], ['u', c.nny], ['u', c.nnz], ['u', c.stride],
      ['u', c.nPlane], ['f', omega0], ['u', 0], ['u', 0],
    ];
    const binds = { 2: B, 3: f.E, 4: f.MASK, 5: c.MASK, 6: BC };
    if (!fromZero) binds[1] = X;
    if (usesS) binds[7] = this.S;
    const gx = Math.ceil(c.nnx / 7), gy = Math.ceil(c.nny / 7), gz = Math.ceil(c.nnz / f.bzC);
    const key = `f3_resrest_${fromZero ? 'Z' : 'X'}_f${f16X ? 1 : 0}${f16B ? 1 : 0}${f16BC ? 1 : 0}${f16E ? 1 : 0}_l${lf}_bz${f.bzC}_nu${this.o.nu}`;
    return this.op3D(key, () => WF.residRestrictShader(this.o.nu, {
      fromZero, bzC: f.bzC,
      f16X, f16B, f16BC, f16E, eScale: f.eScale, bScaleMul: f.bScaleMul,
    }), words, binds, gx, gy, gz);
  }

  opEnergyDot(Z, slot, { f16Z = null, scZSlot = WF.SL_FAST.SC_Z_CUR } = {}) {
    const lv = this.levels[0];
    const zF16 = f16Z !== null ? f16Z : (Z === this.z ? !!this.o.packL0Z : !!this.o.packP);
    const gx = Math.ceil(lv.nex / 16), gy = Math.ceil(lv.ney / 16), gz = Math.ceil(lv.nez / lv.bz);
    const binds = { 1: Z, 2: lv.E, 3: lv.MASK, 4: this.PART_BIG };
    if (zF16) binds[5] = this.S;
    const key = `f3_edot_z${zF16 ? 1 : 0}_e${lv.f16E ? 1 : 0}_s${scZSlot}_bz${lv.bz}_nu${this.o.nu}`;
    const p1 = this.op3D(key, () => WF.energyDotShader(this.o.nu, {
      bz: lv.bz, f16Z: zF16, f16E: lv.f16E, eScale: lv.eScale, scZSlot,
    }), this.gridWords(lv), binds, gx, gy, gz);
    const p2 = this.opReduceFinalFast(gx * gy * gz, [slot, -1, -1, -1]);
    return [p1, p2];
  }

  opCgEnergyDot(pIn, pOut, sCurRZ, sPrevRZ, sPrevOpen, sPQ, sPR) {
    const lv = this.levels[0];
    const f16Z = !!this.o.packL0Z, f16P = !!this.o.packP, f16R = !!this.o.packL0R, f16E = lv.f16E;
    const gx = Math.ceil(lv.nex / 16), gy = Math.ceil(lv.ney / 16), gz = Math.ceil(lv.nez / lv.bz);
    const words = [...this.gridWords(lv), ['u', sCurRZ], ['u', sPrevRZ], ['u', sPrevOpen], ['u', 0]];
    const binds = { 1: this.z, 2: pIn, 3: this.r, 4: lv.E, 5: lv.MASK, 6: this.S, 7: pOut, 8: this.PART_BIG };
    const key = `f3_cgedot_f${f16Z ? 1 : 0}${f16P ? 1 : 0}${f16R ? 1 : 0}${f16E ? 1 : 0}_bz${lv.bz}_nu${this.o.nu}`;
    const p1 = this.op3D(key, () => WF.cgEnergyDotShader(this.o.nu, {
      bz: lv.bz, f16Z, f16P, f16R, f16E, eScale: lv.eScale,
    }), words, binds, gx, gy, gz);
    const p2 = this.op3D('f3_redcge', WF.reduceFinalCgEnergyShader,
      [['u', gx * gy * gz], ['u', sPQ], ['u', sPR], ['u', sCurRZ], ['u', sPrevRZ], ['u', sPrevOpen], ['u', 0], ['u', 0]],
      { 1: this.PART_BIG, 2: this.S }, 1, 1, 1);
    return [p1, p2];
  }

  opCgXpbyDot(sCurRZ, sPrevRZ, sPrevOpen, sPR, pBuf = this.p) {
    const lv = this.levels[0];
    const f16P = !!this.o.packP, f16Z = !!this.o.packL0Z, f16R = !!this.o.packL0R;
    const anyF16 = f16P || f16Z || f16R;
    const n = anyF16 ? lv.nVecP : lv.nVec;
    const nparts = Math.min(this.maxParts, Math.max(1, Math.ceil(n / 256)));
    const words = anyF16
      ? [['u', n], ['u', sCurRZ], ['u', sPrevRZ], ['u', sPrevOpen], ['u', lv.nny], ['u', lv.nnz], ['u', lv.stride], ['u', lv.nPlane]]
      : [['u', n], ['u', sCurRZ], ['u', sPrevRZ], ['u', sPrevOpen]];
    const key = `f3_cgxpby_f${f16P ? 1 : 0}${f16Z ? 1 : 0}${f16R ? 1 : 0}`;
    const p1 = this.op3D(key, () => WF.cgXpbyDotShader({ f16P, f16Z, f16R }),
      words, { 1: this.S, 2: pBuf, 3: this.z, 4: this.r, 5: this.PART_BIG }, nparts, 1, 1);
    const p2 = this.opReduceFinalFast(nparts, [sPR, -1, -1, -1]);
    return [p1, p2];
  }

  opVUpdateAEStats(vIn, Z, vOut, sRZ, sPQ, statsBase, rrSlot, doUpdate = true, cgMeta = null, { f16Z = null, commitScales = false } = {}) {
    const lv = this.levels[0];
    const ribbonLoad = !!this.useRibbonLoad;
    const zF16 = doUpdate && (f16Z !== null ? f16Z : (Z === this.z ? !!this.o.packL0Z : !!this.o.packP));
    const f16AE = !!this.o.packAE;
    const gx = Math.ceil(lv.nex / 16), gy = Math.ceil(lv.ney / 16), gz = Math.ceil(lv.nez / lv.bz);
    const words = [...this.gridWords(lv), ['u', sRZ], ['u', sPQ], ['f', 1 / (this.Cref || 1)], ['u', 0]];
    const binds = { 1: vIn, 3: lv.E, 4: lv.MASK, 7: this.AE, 8: this.PART_BIG };
    if (doUpdate) Object.assign(binds, { 2: Z, 5: this.S, 6: vOut });
    else if (ribbonLoad) binds[5] = this.S;
    const extraU = ribbonLoad ? { 9: this.loadU, 10: this.loadTexView } : { 9: this.loadU };
    const key = `f3_vupdae_${doUpdate ? 'U' : 'E'}${ribbonLoad ? '_rl' : ''}_z${zF16 ? 1 : 0}_e${lv.f16E ? 1 : 0}_a${f16AE ? 1 : 0}_bz${lv.bz}_nu${this.o.nu}`;
    const p1 = this.op3D(key, () => WF.vUpdateAEStatsShader(this.o.nu, {
      doUpdate, ribbonLoad, bz: lv.bz, f16Z: zF16, f16E: lv.f16E, eScale: lv.eScale,
      f16AE, aeScale: this.aeScale,
    }), words, binds, gx, gy, gz, extraU);
    const gw = this.gateWords();
    const gslot = gw[0][1], gmax = gw[1][1], ffslot = gw[2][1];
    const sPrevOpen = cgMeta ? cgMeta.sPrevOpen : 0;
    const sPrevRZ = cgMeta ? cgMeta.sPrevRZ : 0;
    const sPR = cgMeta ? cgMeta.sPR : 0;
    const p2 = this.op3D('f3_redstats', WF.reduceFinalStatsShader,
      [['u', gx * gy * gz], ['u', statsBase], ['u', rrSlot], ['u', gslot],
        ['u', ffslot], ['f', gmax], ['u', sPrevOpen], ['u', sPrevRZ],
        ['u', sPR], ['u', commitScales ? 1 : 0], ['u', 0], ['u', 0]],
      { 1: this.PART_BIG, 2: this.S }, 1, 1, 1);
    return [p1, p2];
  }

  opReduceFinalFast(nparts, slots) {
    const words = [['u', nparts], ['i', slots[0] ?? -1], ['i', slots[1] ?? -1], ['i', slots[2] ?? -1],
      ['i', slots[3] ?? -1], ['u', 0], ['u', 0], ['u', 0]];
    return this.op3D('f3_redfin', WF.reduceFinalFastShader, words, { 1: this.PART_BIG, 2: this.S }, 1, 1, 1);
  }

  opReduceFinalVcycle(nparts, sRZ, sRR, updateScales) {
    return this.op3D('f3_redvc', WF.reduceFinalVcycleShader,
      [['u', nparts], ['i', sRZ], ['i', sRR], ['u', updateScales ? 1 : 0]],
      { 1: this.PART_BIG, 2: this.S }, 1, 1, 1);
  }

  opCommitScales(mode) {
    return this.op3D('f3_commitsc', WF.commitScalesShader,
      [['u', mode], ['u', 0], ['u', 0], ['u', 0]],
      { 1: this.S }, 1, 1, 1);
  }

  opNodalCopy(Y, X, { f16Dst = false, f16Src = false, scDstSlot = WF.SL_FAST.SC_Z_CUR, scSrcSlot = WF.SL_FAST.SC_Z_CUR } = {}) {
    const lv = this.levels[0];
    if (!f16Dst && !f16Src) return this.vec('copy', Y, X, lv.nVec);
    const nwg = Math.min(4096, Math.max(1, Math.ceil(lv.nVecP / 256)));
    const binds = { 1: Y, 2: X, 3: this.S };
    const key = `f3_ncopy_${f16Dst ? 1 : 0}_${f16Src ? 1 : 0}_${scDstSlot}_${scSrcSlot}`;
    return this.op3D(key, () => WF.nodalCopyShader({ f16Dst, f16Src, scDstSlot, scSrcSlot }),
      [['u', lv.nny], ['u', lv.nnz], ['u', lv.stride], ['u', lv.nPlane]], binds, nwg, 1, 1);
  }

  opNodalDot(A, B, slot, { f16A = false, f16B = false, scASlot = WF.SL_FAST.SC_P_IN, scBSlot = WF.SL_FAST.SC_Z_CUR } = {}) {
    const lv = this.levels[0];
    if (!f16A && !f16B) return this.dot(A, B, slot, lv.nVec);
    const nparts = Math.min(this.maxParts, Math.max(1, Math.ceil(lv.nVecP / 256)));
    const binds = { 1: A, 2: B, 3: this.PART_BIG, 4: this.S };
    const key = `f3_ndot_${f16A ? 1 : 0}_${f16B ? 1 : 0}_${scASlot}_${scBSlot}`;
    const p1 = this.op3D(key, () => WF.nodalDotShader({ f16A, f16B, scASlot, scBSlot }),
      [['u', lv.nny], ['u', lv.nnz], ['u', lv.stride], ['u', lv.nPlane]], binds, nparts, 1, 1);
    const p2 = this.opReduceFinalFast(nparts, [slot, -1, -1, -1]);
    return [p1, p2];
  }

  opNodalAxpyXpby(mode, Y, X, sNum, sDen, sgn, {
    f16Y = false, f16X = false,
    scYInSlot = WF.SL_FAST.SC_P_IN, scYOutSlot = WF.SL_FAST.SC_Z_CUR, scXSlot = WF.SL_FAST.SC_Z_CUR,
  } = {}) {
    const lv = this.levels[0];
    if (!f16Y && !f16X) return this.vec(mode, Y, X, lv.nVec, sgn, sNum, -1, sDen);
    const nwg = Math.min(4096, Math.max(1, Math.ceil(lv.nVecP / 256)));
    const key = `f3_n${mode}_${f16Y ? 1 : 0}_${f16X ? 1 : 0}_${scYInSlot}_${scYOutSlot}_${scXSlot}`;
    return this.op3D(key, () => WF.nodalAxpyXpbyShader({ mode, f16Y, f16X, scYInSlot, scYOutSlot, scXSlot }),
      [['u', lv.nny], ['u', lv.nnz], ['u', lv.stride], ['u', lv.nPlane], ['u', sNum], ['u', sDen], ['f', sgn], ['u', 0]],
      { 1: this.S, 2: Y, 3: X }, nwg, 1, 1);
  }

  opPoolE(lc) {
    const c = this.levels[lc], f = this.levels[lc - 1];
    const threads = c.f16E ? c.neP : c.ne;
    const key = `f3_poolE_f${f.f16E ? 1 : 0}_c${c.f16E ? 1 : 0}_l${lc}`;
    return this.op(key, () => WF.poolEShader({
      f16F: f.f16E, f16C: c.f16E, eScaleF: f.eScale, eScaleC: c.eScale,
    }), [['u', c.nex], ['u', c.ney], ['u', c.nez], ['u', c.ne]], { 1: f.E, 2: c.E }, threads);
  }

  interpOp() {
    if (!this.o.packE) {
      return this.dop('f3_interpE', WF.interpEShader, { 1: this.phi, 2: this.E });
    }
    const lv0 = this.levels[0];
    return this.op('f3_interpE16',
      () => WF.interpPackedEShader({ eScale: lv0.eScale }),
      this.dpWords(), { 1: this.phi, 2: this.E }, lv0.neP);
  }

  opCoarseFactor() {
    const c = this.levels.at(-1);
    const words = [['u', c.nex], ['u', c.ney], ['u', c.nez], ['u', c.ndof], ['u', c.nnx], ['u', c.nny], ['u', c.stride], ['u', c.nPlane]];
    return this.op3D('f3_cfactor', WF.coarseFactorRediscShader, words, { 1: this.Ltri, 2: c.E, 3: this.K0, 4: c.MASK }, 1, 1, 1);
  }

  opCoarseSolve(B, X) {
    const c = this.levels.at(-1);
    const words = [['u', c.nex], ['u', c.ney], ['u', c.nez], ['u', c.ndof], ['u', c.nnx], ['u', c.nny], ['u', c.stride], ['u', c.nPlane]];
    return this.op3D('f3_csolve', WF.coarseSolveRediscShader, words, { 1: this.Ltri, 2: B, 3: X, 4: c.MASK }, 1, 1, 1);
  }

  // ------------------------------------------------------------------ hierarchy & V-cycle
  hierarchyOps({ skipPool1 = false } = {}) {
    const L = this.levels.length - 1;
    const ops = [];
    for (let l = skipPool1 ? 2 : 1; l <= L; l++) ops.push(this.opPoolE(l));
    ops.push(this.opCoarseFactor());
    return ops;
  }

  // Symmetric block-Jacobi/Chebyshev V-cycle with fused resid+restrict, fused prolong+post-smooth(+dotRZ),
  // and optional fuseJac0 ('resid' skips L0 jac0 via residJac0; 'onfly' eliminates jac0+zTmp; 'hybrid' = resid L0 + onfly coarse).
  vcycleOps(ops, rhs, out, { doDotRZ = false, sRZ = -1, sRR = -1, updateScales = this.usesDynScales, skipL0Jac0 = false } = {}) {
    const L = this.levels.length - 1;
    const fMode = this.o.fuseJac0 === true ? 'onfly' : this.o.fuseJac0;
    const rec = (l, b) => {
      const lv = this.levels[l];
      if (l === L) {
        ops.push(this.opCoarseSolve(b, lv.xA));
        return lv.xA;
      }
      const deg = l === 0 ? this.o.chebDeg0 : this.o.chebDegC;
      const preW = deg === 1 ? [this.w1] : this.preW2;
      const postW = deg === 1 ? [this.w1] : this.postW2;
      const bufs = l === 0 ? [out, this.zTmp] : [lv.xA, lv.xB];
      const nb = this.levels[l + 1].b;

      const onflyHere = (fMode === 'onfly') || (fMode === 'hybrid' && l >= 1);

      if (onflyHere && deg === 1) {
        ops.push(this.opResidRestrict(l, null, b, nb, { fromZero: true, omega0: preW[0] }));
        const xc = rec(l + 1, nb);
        ops.push(...this.opBlkJacobi(l, null, b, bufs[0], postW[0], {
          fromZero: true, omega0: preW[0], xc,
          doDotRZ: l === 0 && doDotRZ, sRZ, sRR, updateScales,
        }));
        return bufs[0];
      }

      if (onflyHere && deg === 2) {
        let cur = 0;
        ops.push(...this.opBlkJacobi(l, null, b, bufs[0], preW[1], { fromZero: true, omega0: preW[0] }));
        ops.push(this.opResidRestrict(l, bufs[cur], b, nb));
        const xc = rec(l + 1, nb);
        for (let s = 0; s < deg; s++) {
          const isFirst = (s === 0);
          const isLastL0 = (l === 0 && s === deg - 1 && doDotRZ);
          ops.push(...this.opBlkJacobi(l, bufs[cur], b, bufs[1 - cur], postW[s], {
            xc: isFirst ? xc : null,
            doDotRZ: isLastL0, sRZ, sRR, updateScales,
          }));
          cur = 1 - cur;
        }
        if (cur !== 0) throw new Error('vcycle parity');
        return bufs[0];
      }

      // Explicit jac0 path (with optional skipL0Jac0 when residJac0 already filled zTmp!)
      let cur = 1;
      if (!(l === 0 && skipL0Jac0)) {
        ops.push(this.opJac0(l, b, bufs[cur], preW[0]));
      }
      for (let s = 1; s < deg; s++) {
        ops.push(...this.opBlkJacobi(l, bufs[cur], b, bufs[1 - cur], preW[s]));
        cur = 1 - cur;
      }
      ops.push(this.opResidRestrict(l, bufs[cur], b, nb));
      const xc = rec(l + 1, nb);
      for (let s = 0; s < deg; s++) {
        const isFirst = (s === 0);
        const isLastL0 = (l === 0 && s === deg - 1 && doDotRZ);
        ops.push(...this.opBlkJacobi(l, bufs[cur], b, bufs[1 - cur], postW[s], {
          xc: isFirst ? xc : null,
          doDotRZ: isLastL0, sRZ, sRR, updateScales,
        }));
        cur = 1 - cur;
      }
      if (cur !== 0) throw new Error('vcycle parity');
      return bufs[0];
    };
    rec(0, rhs);
  }

  // ------------------------------------------------------------------ phase-field design op builders
  opGradBlurX(OUT, { doObj = false, statsBase = SL.STATS } = {}) {
    const lv0 = this.levels[0];
    const o = this.o;
    const useRegions = !!this.useRegions;
    const usePad = !useRegions && this.useLoadPad;
    const f16AE = !!o.packAE;
    const f16Out = !!o.packDesign;
    const gScale = f16Out ? this.gScale : 1.0;
    const bz = Math.min(lv0.bz, 16); // keep gradBlurX Z-tile 16 for high occupancy across 2x256 XY WGs
    const gx = Math.ceil(lv0.nex / 256), gy = lv0.ney, gz = Math.ceil(lv0.nez / bz);
    const binds = { 1: this.phi, 2: this.AE, 3: OUT };
    if (doObj) binds[5] = this.PART_BIG;
    if (useRegions) binds[8] = this.regMask;
    const extraU = usePad ? { 8: this.padU } : null;
    const key = `f3_gradbx_p${o.sdsPasses}_w${o.sdsW}_pd${useRegions ? 2 : (usePad ? 1 : 0)}_o${doObj ? 1 : 0}_a${f16AE ? 1 : 0}_d${f16Out ? 1 : 0}_gs${gScale}_bz${bz}`;
    const p1 = this.op3D(key,
      () => WF.gradBlurXShader({
        passes: o.sdsPasses, w: o.sdsW, doObj, bz,
        f16AE, aeScale: this.aeScale, f16Out, gScale, usePad, useRegions,
      }),
      this.dpWords(), binds, gx, gy, gz, extraU);
    if (!doObj) return [p1];
    const p2 = this.opReduceFinalFast(gx * gy * gz, [statsBase + 3, statsBase + 4, statsBase + 5, statsBase + 6]);
    return [p1, p2];
  }

  opBlur1dWide(axis, X, Y, { fuseScale = false, applyPadMask = false } = {}) {
    const lv0 = this.levels[0];
    const o = this.o;
    const maskHere = !!(applyPadMask && axis === 2 && !fuseScale);
    const useRegions = maskHere && !!this.useRegions;
    const usePad = maskHere && !useRegions && this.useLoadPad;
    const f16XY = !!o.packDesign;
    const gInvScale = (f16XY && fuseScale) ? (1.0 / this.gScale) : 1.0;
    const dScale = (f16XY && fuseScale) ? this.dScale : 1.0;
    const tile = o.sdsPasses <= 8 ? 64 : 32;
    let gx, gy, gz;
    if (axis === 0) { gx = Math.ceil(lv0.nex / 256); gy = lv0.ney; gz = f16XY ? (lv0.nez >> 1) : lv0.nez; }
    else if (axis === 1) { gx = Math.ceil(lv0.nex / 32); gy = Math.ceil(lv0.ney / tile); gz = f16XY ? (lv0.nez >> 1) : lv0.nez; }
    else { gx = Math.ceil(lv0.nex / 32); gy = lv0.ney; gz = Math.ceil(lv0.nez / tile); }
    const words = this.dpWords();
    if (fuseScale) words[WF.MV_WORD] = ['f', o.sdsTau];
    const binds = { 1: X, 2: Y };
    if (fuseScale) binds[3] = this.phi;
    if (useRegions) binds[8] = this.regMask;
    const extraU = usePad ? { 8: this.padU } : null;
    const key = `f3_blur${axis}_p${o.sdsPasses}_w${o.sdsW}_sc${fuseScale ? 1 : 0}_pd${useRegions ? 2 : (usePad ? 1 : 0)}_d${f16XY ? 1 : 0}_gi${gInvScale}_ds${dScale}`;
    return this.op3D(key,
      () => WF.blur1dWideShader(axis, {
        passes: o.sdsPasses, w: o.sdsW, fuseScale,
        f16XY, gInvScale, dScale, usePad, useRegions,
      }),
      words, binds, gx, gy, gz, extraU);
  }

  opMmEvalSelect(D, sb) {
    const lv0 = this.levels[0];
    const f16AE = !!this.o.packAE;
    const f16D = !!this.o.packDesign;
    const dInvScale = f16D ? (1.0 / this.dScale) : 1.0;
    const bz = Math.min(lv0.bz, 16);
    const gx = Math.ceil(lv0.nex / 16), gy = Math.ceil(lv0.ney / 16), gz = Math.ceil(lv0.nez / bz);
    const nparts = gx * gy * gz;
    const p1 = this.op3D(`f3_mmevald_a${f16AE ? 1 : 0}_d${f16D ? 1 : 0}_di${dInvScale}_bz${bz}`,
      () => WF.mmEvalDeltaShader({
        bz, f16AE, aeScale: this.aeScale, f16D, dInvScale,
      }),
      this.dpWords(sb), { 1: this.phi, 2: this.AE, 3: D, 4: this.S, 5: this.PART_BIG }, gx, gy, gz);
    const fw = this.dpWords(sb);
    fw[WF.NPARTS_WORD] = ['u', nparts];
    const p2 = this.op3D('f3_mmselfin', WF.mmSelectFinalShader,
      fw, { 1: this.PART_BIG, 2: this.S }, 1, 1, 1);
    return [p1, p2];
  }

  opSelectRelaxInterp(D, sb, { mode = 'rb0', useStep = true, writeE = true, fusePoolE1 = false } = {}) {
    const lv0 = this.levels[0];
    const lv1 = this.levels[1];
    const useRegions = !!this.useRegions;
    const usePad = !useRegions && this.useLoadPad;
    const f16AE = !!this.o.packAE;
    const f16D = !!this.o.packDesign;
    const dInvScale = f16D ? (1.0 / this.dScale) : 1.0;
    const f16E = lv0.f16E;
    const doPool1 = (mode === 'jacobi' && writeE && fusePoolE1 && lv1);
    const bz = Math.min(lv0.bz, 16);
    const gx = Math.ceil(lv0.nex / 16), gy = Math.ceil(lv0.ney / 16), gz = Math.ceil(lv0.nez / bz);
    const binds = { 1: this.phi, 2: this.AE, 4: this.S };
    if (useStep) binds[3] = D;
    if (mode === 'jacobi') binds[5] = this.phiR;
    if (writeE) binds[6] = this.E;
    if (doPool1) binds[7] = lv1.E;
    if (useRegions) binds[8] = this.regMask;
    const extraU = usePad ? { 8: this.padU } : null;
    const key = `f3_sri_${mode}_st${useStep ? 1 : 0}_e${writeE ? 1 : 0}_p1${doPool1 ? 1 : 0}_pd${useRegions ? 2 : (usePad ? 1 : 0)}_a${f16AE ? 1 : 0}_d${f16D ? 1 : 0}_fe${f16E ? 1 : 0}_di${dInvScale}_bz${bz}`;
    return this.op3D(key,
      () => WF.selectRelaxInterpShader({
        mode, useStep, writeE, fusePoolE1: doPool1, bz,
        f16AE, aeScale: this.aeScale, f16D, dInvScale, f16E,
        eScale0: lv0.eScale, eScale1: lv1 ? lv1.eScale : 1024.0, usePad, useRegions,
      }),
      this.dpWords(sb), binds, gx, gy, gz, extraU);
  }

  opDobjFast(base = SL.STATS) {
    const lv0 = this.levels[0];
    const bz = Math.min(lv0.bz, 16);
    const gx = Math.ceil(lv0.nex / 16), gy = Math.ceil(lv0.ney / 16), gz = Math.ceil(lv0.nez / bz);
    const p1 = this.op3D(`f3_dobj_bz${bz}`,
      () => WF.dobjFastShader({ bz }),
      this.dpWords(), { 1: this.phi, 2: this.PART_BIG }, gx, gy, gz);
    const p2 = this.opReduceFinalFast(gx * gy * gz, [base + 3, base + 4, base + 5, base + 6]);
    return [p1, p2];
  }

  opSoaAxpy(Y, X, sNum, sDen, { f16X = null } = {}) {
    const lv = this.levels[0];
    const xF16 = f16X !== null ? f16X : (X === this.z ? !!this.o.packL0Z : !!this.o.packP);
    if (!xF16) {
      const n = lv.nVec;
      const nwg = Math.min(4096, Math.max(1, Math.ceil(n / 256)));
      return this.op3D('f3_soaaxpy_0', () => WF.soaAxpyShader({ f16X: false }),
        [['u', n], ['u', sNum], ['u', sDen], ['u', 0]],
        { 1: this.S, 2: Y, 3: X }, nwg, 1, 1);
    }
    const nwg = Math.min(4096, Math.max(1, Math.ceil(lv.nVecP / 256)));
    return this.op3D('f3_soaaxpy_1', () => WF.soaAxpyShader({ f16X: true }),
      [['u', lv.nny], ['u', lv.nnz], ['u', lv.stride], ['u', lv.nPlane], ['u', sNum], ['u', sDen], ['u', 0], ['u', 0]],
      { 1: this.S, 2: Y, 3: X }, nwg, 1, 1);
  }

  statsOps(X = this.v, R = this.r, base = SL.STATS) {
    const lv0 = this.levels[0];
    const ribbonLoad = !!this.useRibbonLoad;
    const f16R = (R === this.r) && !!this.o.packL0R;
    const nparts = Math.min(this.maxParts, Math.max(1, Math.ceil(lv0.nn / 256)));
    const binds = { 1: this.PART_BIG, 2: X, 3: R, 4: lv0.MASK };
    if (f16R || ribbonLoad) binds[5] = this.S;
    const extraU = ribbonLoad ? { 9: this.loadU, 10: this.loadTexView } : { 9: this.loadU };
    const p1 = this.op3D(`f3_soastats_r${f16R ? 1 : 0}${ribbonLoad ? '_rl' : ''}`, () => WF.soaStatsShader({ f16R, ribbonLoad }), this.gridWords(lv0),
      binds, nparts, 1, 1, extraU);
    const p2 = this.opReduceFinalFast(nparts, [base, base + 1, base + 2, -1]);
    return [p1, p2, ...this.opDobjFast(base)];
  }

  auditEvalOps() {
    const ops = [];
    if (this.o.packL0R) ops.push(this.opCommitScales(6));
    ops.push(this.opMat(0, 'resid', this.v, this.r, this.f));
    ops.push(...this.statsOps());
    return ops;
  }

  // ------------------------------------------------------------------ tightSolve & init
  async tightSolve(tol = this.o.tightTol, maxIt = this.o.tightMaxIt) {
    const X = this.vBufs[this.vIdx];
    const Q = this.vBufs[1 - this.vIdx];
    const R = this.r, P = this.p, Z = this.z;
    const base = SL.TIGHT;
    const o = this.o;
    const usesDyn = this.usesDynScales;
    const key = `tight_${this.vIdx}_${this.id(P)}`;
    let pr = this.progs.get(key);
    const fuseResidJ0 = (o.fuseJac0 === 'resid' || o.fuseJac0 === 'hybrid') && !!this.zTmp;
    const preW0 = o.chebDeg0 === 1 ? this.w1 : this.preW2[0];
    if (!pr) {
      const init = [];
      if (usesDyn) init.push(this.opCommitScales(8)); // ensure SC_R_CUR, SC_Z_CUR <= SC_*_OPEN before iter 0
      init.push(this.opMat(0, 'resid', X, R, this.f, fuseResidJ0 ? { zTmpOut: this.zTmp, omega0: preW0 } : {}));
      this.vcycleOps(init, R, Z, { doDotRZ: true, sRZ: base + 1, sRR: base + 4, updateScales: usesDyn, skipL0Jac0: fuseResidJ0 });
      init.push(this.opNodalCopy(P, Z, { f16Dst: !!o.packP, f16Src: !!o.packL0Z }));
      if (usesDyn) init.push(this.opCommitScales(1)); // SC_P_IN = SC_Z_CUR

      const batch = [];
      for (let j = 0; j < 2; j++) {
        const cur = base + 1 + j, nxt = base + 1 + (1 - j), pq = base + 3;
        batch.push(this.opMat(0, 'matvec', P, Q, null, { f16X: !!o.packP, f16Y: false, scXSlot: WF.SL_FAST.SC_P_IN }));
        batch.push(...this.opNodalDot(P, Q, pq, { f16A: !!o.packP, f16B: false, scASlot: WF.SL_FAST.SC_P_IN }));
        batch.push(this.opNodalAxpyXpby('axpy', X, P, cur, pq, 1, { f16Y: false, f16X: !!o.packP, scXSlot: WF.SL_FAST.SC_P_IN }));
        if (o.packL0R) {
          batch.push(this.opCommitScales(6));
          batch.push(this.opMat(0, 'resid', X, R, this.f, fuseResidJ0 ? { zTmpOut: this.zTmp, omega0: preW0 } : {}));
        } else {
          batch.push(this.opNodalAxpyXpby('axpy', R, Q, cur, pq, -1, { f16Y: false, f16X: false }));
          if (usesDyn) batch.push(this.opCommitScales(6));
        }
        this.vcycleOps(batch, R, Z, { doDotRZ: true, sRZ: nxt, sRR: base + 4, updateScales: usesDyn, skipL0Jac0: fuseResidJ0 && !!o.packL0R });
        batch.push(this.opNodalAxpyXpby('xpby', P, Z, nxt, cur, 1, {
          f16Y: !!o.packP, f16X: !!o.packL0Z,
          scYInSlot: WF.SL_FAST.SC_P_IN, scYOutSlot: WF.SL_FAST.SC_Z_CUR, scXSlot: WF.SL_FAST.SC_Z_CUR,
        }));
        if (usesDyn) batch.push(this.opCommitScales(1)); // SC_P_IN = SC_Z_CUR
      }
      pr = { init, batch };
      this.progs.set(key, pr);
    }
    let res = await this.submit([{ name: 'solve', ops: pr.init }]);
    if (this.useRibbonLoad && res.S[SL.FF] > 0) this.fNorm = Math.sqrt(res.S[SL.FF]);
    const fn = this.fNorm || 1;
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

  async init(phi0 = this.o.phi0) {
    this.setPhi(new Float32Array(this.N).fill(phi0));
    const zeros = new Float32Array(this.levels[0].nVec);
    this.device.queue.writeBuffer(this.vBufs[0], 0, zeros);
    this.device.queue.writeBuffer(this.vBufs[1], 0, zeros);
    this.vIdx = 0;
    this.v = this.vBufs[0];
    this.p = this.pBufs[0];
    this.device.queue.writeBuffer(this.S, SL.SCALE * 4, new Float32Array([1]));
    this.device.queue.writeBuffer(this.S, (SL.STATE + 48) * 4, new Float32Array([1, 0, 0]));
    if (this.lastFy !== undefined) this.initDynScalesFromFy(this.lastFy);
    this.updateLoadPad();
    this.padPrev = null; // phi was just re-initialized: nothing to restore
    if (this.useRegions && this._lastPrims) {
      this._writeRegionUniforms(this._lastPrims, { initOnly: true, ribbonLoad: this.useRibbonLoad, totalF: this._lastTotalF });
      const ops = [this.opRegionUpdate()];
      if (this.useRibbonLoad) ops.push(...this.opRibbonLoadOps(this._lastTotalF, 1));
      await this.submit([{ name: 'reg_init', ops }], { read: false });
      this._writeRegionUniforms(this._lastPrims, { initOnly: false, ribbonLoad: this.useRibbonLoad, totalF: this._lastTotalF });
    } else if (this.useLoadPad) {
      await this.submit([{ name: 'pad', ops: this.opMovePad() }], { read: false });
      // under the initial pad there was never any design (only the uniform start value): moving away leaves void
      const e = this.device.createCommandEncoder(); e.clearBuffer(this.padSave); this.device.queue.submit([e.finish()]);
    }
    await this.rebuild();
    await this.tightSolve(1e-6, 400);
    const r = await this.submit([{ name: 's', ops: this.auditEvalOps() }]);
    this.Cref = r.S[SL.STATS];
    if (this.useRibbonLoad && r.S[SL.FF] > 0) this.fNorm = Math.sqrt(r.S[SL.FF]);
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.DOBJ_DIRTY * 4, new Float32Array([0, 0]));
    this.progs.clear();
    this.iter = 0;
    return this.Cref;
  }

  // ------------------------------------------------------------------ MM program
  mmProgram(parity = this.vIdx) {
    const key = 'mm_' + parity;
    let pr = this.progs.get(key);
    if (pr) return pr;
    const o = this.o, N = this.N;
    const vIn = this.vBufs[parity], vOut = this.vBufs[1 - parity];
    const pIn = this.pBufs[parity], pOut = this.pBufs[1 - parity];
    const k = o.stateSteps;
    const usesDyn = this.usesDynScales;

    const useAdaptive2 = (k === 1 && o.adaptiveState >= 2);
    const useIndDesign = !!(o.gateSkip || o.fuseDobj);
    const indEntries = [];
    const indMap = new Map();
    const wrapInd = (op, groupId) => {
      if (!op) return op;
      const wz = op.wz || 1;
      const kInd = `${groupId}:${op.wx},${op.wy},${wz}`;
      let slot = indMap.get(kInd);
      if (slot === undefined) {
        slot = indEntries.length;
        if (slot >= this.maxIndSlots) throw new Error('exceeded maxIndSlots');
        indMap.set(kInd, slot);
        indEntries.push([op.wx, op.wy, wz, groupId]);
      }
      return { ...op, indirect: { buf: this.indBuf, offset: slot * 16 } };
    };
    const maybeInd = (op, groupId) => (useIndDesign ? wrapInd(op, groupId) : op);

    // Fast state phase
    const state = [];
    let stateCtrlPlaceholder = -1;
    const fuseResidJ0 = (o.fuseJac0 === 'resid' || o.fuseJac0 === 'hybrid') && !!this.zTmp;
    const preW0 = o.chebDeg0 === 1 ? this.w1 : this.preW2[0];
    if (k === 1) {
      const rz = SL.STATE, pq = SL.STATE + 1, rr = SL.STATE + 40;
      const sPrevOpen = SL.STATE + 48, sPrevRZ = SL.STATE + 49, sPR = SL.STATE + 50;
      state.push(this.opMat(0, 'resid', vIn, this.r, this.f, fuseResidJ0 ? { zTmpOut: this.zTmp, omega0: preW0 } : {}));
      this.vcycleOps(state, this.r, this.z, { doDotRZ: true, sRZ: rz, sRR: rr, updateScales: usesDyn, skipL0Jac0: fuseResidJ0 });
      if (o.cgCarry) {
        if (o.fuseCgEnergy) {
          state.push(...this.opCgEnergyDot(pIn, pOut, rz, sPrevRZ, sPrevOpen, pq, sPR));
          state.push(...this.opVUpdateAEStats(vIn, pOut, vOut, sPR, pq, SL.STATS, rr, true,
            { sPrevOpen, sPrevRZ, sPR }, { f16Z: !!o.packP, commitScales: usesDyn }));
        } else {
          state.push(...this.opCgXpbyDot(rz, sPrevRZ, sPrevOpen, sPR, this.p));
          state.push(...this.opEnergyDot(this.p, pq, { f16Z: !!o.packP, scZSlot: WF.SL_FAST.SC_Z_CUR }));
          state.push(...this.opVUpdateAEStats(vIn, this.p, vOut, sPR, pq, SL.STATS, rr, true,
            { sPrevOpen, sPrevRZ, sPR }, { f16Z: !!o.packP, commitScales: usesDyn }));
        }
      } else {
        state.push(...this.opEnergyDot(this.z, pq, { f16Z: !!o.packL0Z, scZSlot: WF.SL_FAST.SC_Z_CUR }));
        state.push(...this.opVUpdateAEStats(vIn, this.z, vOut, rz, pq, SL.STATS, rr, true,
          null, { f16Z: !!o.packL0Z, commitScales: usesDyn }));
      }
      if (useAdaptive2) {
        stateCtrlPlaceholder = state.length;
        state.push(null);
        const st2 = [];
        st2.push(this.opMat(0, 'resid', vOut, this.r, this.f, fuseResidJ0 ? { zTmpOut: this.zTmp, omega0: preW0 } : {}));
        this.vcycleOps(st2, this.r, this.z, { doDotRZ: true, sRZ: rz, sRR: rr, updateScales: usesDyn, skipL0Jac0: fuseResidJ0 });
        if (o.cgCarry) {
          // Keep adaptive step-2 updating pOut in-place so pOut stays active regardless of whether step 2 ran
          st2.push(...this.opCgXpbyDot(rz, sPrevRZ, sPrevOpen, sPR, pOut));
          st2.push(...this.opEnergyDot(pOut, pq, { f16Z: !!o.packP, scZSlot: WF.SL_FAST.SC_Z_CUR }));
          st2.push(this.opSoaAxpy(vOut, pOut, sPR, pq, { f16X: !!o.packP }));
          st2.push(...this.opVUpdateAEStats(vOut, null, vOut, 0, 0, SL.STATS, rr, false,
            { sPrevOpen, sPrevRZ, sPR }, { commitScales: usesDyn }));
        } else {
          st2.push(...this.opEnergyDot(this.z, pq, { f16Z: !!o.packL0Z, scZSlot: WF.SL_FAST.SC_Z_CUR }));
          st2.push(this.opSoaAxpy(vOut, this.z, rz, pq, { f16X: !!o.packL0Z }));
          st2.push(...this.opVUpdateAEStats(vOut, null, vOut, 0, 0, SL.STATS, rr, false,
            null, { commitScales: usesDyn }));
        }
        for (const op of st2) state.push(wrapInd(op, WF.IND_GROUP.STATE2));
      }
    } else if (k === 0) {
      state.push(...this.opVUpdateAEStats(vIn, null, vIn, 0, 0, SL.STATS, SL.STATE + 40, false));
    } else {
      const rr = SL.STATE + 40;
      state.push(this.opMat(0, 'resid', vIn, this.r, this.f));
      for (let j = 0; j < k; j++) {
        const rz = SL.STATE + 2 * j, pq = SL.STATE + 2 * j + 1;
        this.vcycleOps(state, this.r, this.z, { doDotRZ: true, sRZ: rz, sRR: rr, updateScales: usesDyn });
        if (j === 0) state.push(this.opNodalCopy(pOut, this.z, { f16Dst: !!o.packP, f16Src: !!o.packL0Z }));
        else state.push(this.opNodalAxpyXpby('xpby', pOut, this.z, rz, rz - 2, 1, {
          f16Y: !!o.packP, f16X: !!o.packL0Z,
          scYInSlot: WF.SL_FAST.SC_P_IN, scYOutSlot: WF.SL_FAST.SC_Z_CUR, scXSlot: WF.SL_FAST.SC_Z_CUR,
        }));
        if (usesDyn) state.push(this.opCommitScales(1));
        if (j < k - 1) {
          state.push(this.opMat(0, 'matvec', pOut, vOut, null, { f16X: !!o.packP, f16Y: false, scXSlot: WF.SL_FAST.SC_P_IN }));
          state.push(...this.opNodalDot(pOut, vOut, pq, { f16A: !!o.packP, f16B: false, scASlot: WF.SL_FAST.SC_P_IN }));
          state.push(this.opNodalAxpyXpby('axpy', vIn, pOut, rz, pq, 1, { f16Y: false, f16X: !!o.packP, scXSlot: WF.SL_FAST.SC_P_IN }));
          if (o.packL0R) {
            state.push(this.opCommitScales(6));
            state.push(this.opMat(0, 'resid', vIn, this.r, this.f));
          } else {
            state.push(this.opNodalAxpyXpby('axpy', this.r, vOut, rz, pq, -1, { f16Y: false, f16X: false }));
            if (usesDyn) state.push(this.opCommitScales(4));
          }
        } else {
          state.push(...this.opEnergyDot(pOut, pq, { f16Z: !!o.packP, scZSlot: WF.SL_FAST.SC_Z_CUR }));
          state.push(...this.opVUpdateAEStats(vIn, pOut, vOut, rz, pq, SL.STATS, rr, true,
            null, { f16Z: !!o.packP, commitScales: usesDyn }));
        }
      }
    }

    // Stats, Design & Update phases
    const stats = [];
    let designCtrlPlaceholder = -1;
    if (useIndDesign) {
      designCtrlPlaceholder = stats.length;
      stats.push(null);
    }
    const dobjOps = this.opDobjFast(SL.STATS);
    if (o.fuseDobj) {
      for (const op of dobjOps) stats.push(wrapInd(op, WF.IND_GROUP.DOBJ));
    } else {
      stats.push(...dobjOps);
    }

    const canFusePool1 = !!(o.fusePoolE && o.relaxSteps >= 1 && o.relaxMode === 'jacobi' && this.levels.length >= 2);
    const design = [];
    for (let t = 0; t < o.mmInner; t++) {
      const sb = SL.MM + 8 * t;
      const isLastInner = (t === o.mmInner - 1);
      const doObjHere = o.fuseDobj && (t === 0);

      for (const op of this.opGradBlurX(this.dX, { doObj: doObjHere })) {
        design.push(maybeInd(op, WF.IND_GROUP.DESIGN));
      }
      design.push(maybeInd(this.opBlur1dWide(1, this.dX, this.dY), WF.IND_GROUP.DESIGN));
      design.push(maybeInd(this.opBlur1dWide(2, this.dY, this.dX, { fuseScale: true }), WF.IND_GROUP.DESIGN));
      design.push(maybeInd(this.opBlur1dWide(0, this.dX, this.dY), WF.IND_GROUP.DESIGN));
      design.push(maybeInd(this.opBlur1dWide(1, this.dY, this.dX), WF.IND_GROUP.DESIGN));
      design.push(maybeInd(this.opBlur1dWide(2, this.dX, this.dY, { applyPadMask: this.useLoadPad || this.useRegions }), WF.IND_GROUP.DESIGN));
      for (const op of this.opMmEvalSelect(this.dY, sb)) {
        design.push(maybeInd(op, WF.IND_GROUP.DESIGN));
      }
      for (let r = 0; r < o.relaxSteps; r++) {
        const useStep = (r === 0);
        const writeE = isLastInner && (r === o.relaxSteps - 1);
        if (o.relaxMode === 'rb') {
          design.push(maybeInd(this.opSelectRelaxInterp(this.dY, sb, { mode: 'rb0', useStep, writeE: writeE && !o.packE }), WF.IND_GROUP.DESIGN));
          design.push(maybeInd(this.opSelectRelaxInterp(this.dY, sb, { mode: 'rb1', useStep, writeE }), WF.IND_GROUP.DESIGN));
        } else {
          design.push(maybeInd(this.opSelectRelaxInterp(this.dY, sb, {
            mode: 'jacobi', useStep, writeE, fusePoolE1: writeE && canFusePool1,
          }), WF.IND_GROUP.DESIGN));
          design.push(maybeInd(this.vec('copy', this.phi, this.phiR, N), WF.IND_GROUP.DESIGN));
        }
      }
    }
    const update = o.relaxSteps >= 1 ? [] : [maybeInd(this.interpOp(), WF.IND_GROUP.DESIGN)];
    const hier = this.hierarchyOps({ skipPool1: canFusePool1 }).map(op => maybeInd(op, WF.IND_GROUP.DESIGN));

    if (indEntries.length > 0) {
      const tbl = new Uint32Array(indEntries.length * 4);
      indEntries.forEach(([wx, wy, wz, grp], idx) => {
        tbl[4 * idx] = wx; tbl[4 * idx + 1] = wy; tbl[4 * idx + 2] = wz; tbl[4 * idx + 3] = grp;
      });
      const indTableBuf = this.buf(tbl.byteLength);
      this.device.queue.writeBuffer(indTableBuf, 0, tbl);
      const gw = this.gateWords();
      const gslot = gw[0][1], gmax = gw[1][1], ffslot = gw[2][1];
      if (stateCtrlPlaceholder >= 0) {
        state[stateCtrlPlaceholder] = this.op3D('f3_stctrl', WF.stateControlShader,
          [['u', indEntries.length], ['u', gslot], ['u', ffslot], ['f', gmax]],
          { 1: this.S, 2: indTableBuf, 3: this.indBuf }, 1, 1, 1);
      }
      if (designCtrlPlaceholder >= 0) {
        stats[designCtrlPlaceholder] = this.op3D('f3_desctrl', WF.designControlShader,
          [['u', indEntries.length], ['u', gslot], ['u', ffslot], ['f', gmax],
            ['u', o.mmInner], ['u', SL.MM], ['u', o.gateSkip ? 1 : 0], ['u', o.fuseDobj ? 1 : 0]],
          { 1: this.S, 2: indTableBuf, 3: this.indBuf }, 1, 1, 1);
      }
    }

    pr = { state, stats, design, update, hier, diag0: [] };
    this.progs.set(key, pr);
    return pr;
  }

  phasesMM() {
    const pr = this.mmProgram(this.vIdx);
    const rebuild = (this.iter + 1) % this.o.rebuildEvery === 0;
    return [
      { name: 'state', ops: pr.state },
      { name: 'stats', ops: pr.stats },
      { name: 'design', ops: pr.design },
      { name: 'update', ops: [...pr.update, ...(rebuild ? pr.hier : pr.diag0)] },
    ];
  }

  // One MM update encoded into an existing command encoder, with no readback and no await (for a browser frame loop).
  encodeStep(enc) {
    this.encode(enc, this.phasesMM());
    if (this.o.stateSteps >= 1) {
      this.vIdx ^= 1;
      this.v = this.vBufs[this.vIdx];
      if (this.o.fuseCgEnergy) this.p = this.pBufs[this.vIdx];
    }
    this.iter++;
  }

  async stepMM({ read = true } = {}) {
    if (this.o.tightState) await this.tightSolve();
    const res = await this.submit(this.phasesMM(), { read });
    if (this.o.stateSteps >= 1) {
      this.vIdx ^= 1;
      this.v = this.vBufs[this.vIdx];
      if (this.o.fuseCgEnergy) this.p = this.pBufs[this.vIdx];
    }
    this.iter++;
    if (!read) return null;
    const st = this.objFromS(res.S);
    st.choice = [];
    for (let t = 0; t < this.o.mmInner; t++) st.choice.push(res.S[SL.MM + 8 * t + 5]);
    st.times = res.times;
    return st;
  }

  // Release all GPU buffers/textures owned by this solver instance.
  destroy() {
    const seen = new Set();
    const drop = v => {
      if (!v || typeof v !== 'object' || seen.has(v)) return;
      seen.add(v);
      if (typeof v.destroy === 'function' && (v instanceof GPUBuffer || v instanceof GPUTexture || v instanceof GPUQuerySet)) {
        try { v.destroy(); } catch {}
        return;
      }
      if (Array.isArray(v)) { for (const x of v) drop(x); return; }
      if (v instanceof Map) { for (const x of v.values()) drop(x); return; }
      if (v.constructor === Object) { for (const x of Object.values(v)) drop(x); }
    };
    for (const [k, v] of Object.entries(this)) {
      if (k === 'device') continue;
      drop(v);
    }
    this.progs?.clear();
    this.ops?.clear();
    this.ubufs?.clear();
  }
}
