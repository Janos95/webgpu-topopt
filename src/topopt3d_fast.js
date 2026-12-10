// Fast 3D phase-field topology optimization solver (Phases 1, 3, 4).
//   Phase 1: f32 Hadamard + Chebyshev MG + Rediscretized coarse + fused 1-step PCG.
//   Phase 3: wide 11-tap separable blur, masked SDS, no-CAND factored-delta mmEval,
//            fused select+relax+interp, GPU indirect gate-skip & dobj fusion.
//   Phase 4: Z-paired f16 storage via pack2x16float/unpack2x16float with exact power-of-2 dynamic scaling,
//            on-the-fly pre-smooth fusion (fuseJac0 / zero zTmp), fused cgXpbyDot+energyDot (fuseCgEnergy),
//            fused selectRelaxInterp+poolE(L0->L1) (fusePoolE), and Z-tile tuning.
import * as W2 from './wgsl.js';
import * as W3 from './wgsl3d.js';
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
    const model = opts.model ?? 'simp';
    if (model !== 'simp' && model !== 'prw') throw new Error(`unknown model: ${model}`);
    const isPrw = model === 'prw';
    const designFast = opts.designFast ?? true;
    // Phase-4 master preset (default true; set f16Fast: false to reproduce Phase-3; designFast: false, f16Fast: false for Phase-1)
    const f16Fast = opts.f16Fast ?? true;
    super(device, nelx, nely, nelz, {
      model,            // 'simp' (default: phi^3 stiffness, linear volume, [0,1] box + sdsMask) | 'prw' (Penzler-Rumpf-Wirth: phi^2 stiffness, quadratic volume, unconstrained)
      prwFloor0: false, // optional one-sided max(phi, 0)^2 stiffness variant for 'prw' (default false = full square phi^2 over R)
      loadPad: 0,       // optional prescribed solid (phi = 1) pad thickness in cells at the load patch (0 = free phase)
      maxCoarse: 200,   // 4x2x2 coarsest level = 135 DOFs
      rebuildEvery: 1,  // rediscretized E pooling + 135-DOF Cholesky is < 0.5 ms -> rebuild every update
      chebDeg0: 1,      // 1-sweep block-Jacobi on L0
      chebDegC: 2,      // 2-sweep 4th-kind Chebyshev on coarse levels l >= 1
      cgCarry: true,    // exact CG conjugacy across closed-gate updates (zero extra V-cycles, resets when phi moves)
      // Phase-3 fast design options
      designFast,
      mmInner: designFast ? 1 : 2,
      sdsMask: isPrw ? false : designFast,
      sdsUseHc: false,
      relaxMode: 'jacobi',
      gateSkip: designFast,
      fuseDobj: designFast,
      sdsSkipAfter: 0,
      sdsRetryEvery: 20,
      adaptiveState: 1,
      // Phase-4 fusions & Z-paired f16 storage options (each independently toggleable for ablation)
      f16Fast,
      fuseJac0: f16Fast ? 'resid' : false, // false | 'resid' (fuse L0 jac0 into resid) | 'onfly' (zero-zTmp) | 'hybrid' (resid L0 + onfly coarse)
      fuseCgEnergy: f16Fast,               // fuse cgXpbyDot + energyDot with ping-pong pBufs
      fusePoolE: f16Fast && designFast,    // fuse poolE(L0->L1) into selectRelaxInterp
      packMG: f16Fast,                     // Z-paired scaled f16 for coarse MG b_l, xA_l, xB_l (1 <= l < L)
      packL0Z: f16Fast,                    // Z-paired scaled f16 for L0 z (and zTmp if allocated)
      packL0R: false,                      // Z-paired scaled f16 for L0 r (default false: keep exact f32 residual & CG gate)
      packP: f16Fast,                      // Z-paired scaled f16 for CG search direction p
      packE: f16Fast,                      // Z-paired scaled f16 for E (0 <= l < L)
      packDesign: f16Fast && designFast,   // Z-paired scaled f16 for blur temps dX, dY
      packAE: f16Fast && designFast,       // Z-paired scaled sqrt(AE) in f16
      bz0: null,                           // optional override for L0 Z-tile depth (default 16)
      bzC0: null,                          // optional override for L0 restrict coarse Z-tile depth (default 8)
      ...opts,
    });
    if (this.o.model === 'prw') this.o.sdsMask = false;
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

  get isPrw() { return this.o.model === 'prw'; }
  get useLoadPad() { return !!(this.o.loadPad > 0); }
  get modelTag() {
    if (this.isPrw) return this.o.prwFloor0 ? 'prw_fl0' : 'prw';
    return `pen${this.o.pen === 3 ? 3 : 0}`;
  }
  get usesDynScales() {
    const o = this.o;
    return !!(o.packMG || o.packL0Z || o.packL0R || o.packP);
  }
  get usePackDesign() { return !!(this.o.packDesign && this.o.designFast); }
  get usePackAE() { return !!(this.o.packAE && this.o.designFast); }
  get gScale() {
    const o = this.o;
    const nun = o.volPenalty / this.N;
    const gamn = o.gamma / (SIGMA * this.nely * this.nely);
    const ref = this.isPrw ? Math.max(2.0 * nun, gamn, 1e-20) : Math.max(nun, gamn, 1e-20);
    return WF.pow2Floor(16.0 / ref);
  }
  get dScale() {
    return WF.pow2Floor(256.0 / Math.max(this.o.sdsTau, 1e-6));
  }
  setParams(p) {
    super.setParams(p);
    if (this.o.model === 'prw') this.o.sdsMask = false;
    if ('loadPad' in p) this.updateLoadPad();
  }
  objFromS(S, base = SL.STATS) {
    const st = super.objFromS(S, base);
    if (this.isPrw) st.phiMean = S[base + 6] / this.N;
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
    for (const [k, b] of Object.entries(binds)) entries.push({ binding: +k, resource: { buffer: b } });
    if (extraUniforms) {
      for (const [k, b] of Object.entries(extraUniforms)) entries.push({ binding: +k, resource: { buffer: b } });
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
      const eTop = this.isPrw ? 2048.0 : 16384.0;
      const eScale = WF.pow2Floor(eTop / Math.max(this.o.e0 * (1 << l), 1e-30));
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
    const aeWords = this.usePackAE ? lv0.neP : N;
    const desWords = this.usePackDesign ? lv0.neP : N;
    this.AE = this.buf(aeWords * F);
    this.dX = this.buf(desWords * F);
    this.dY = this.buf(desWords * F);
    if (!o.designFast) {
      this.phiR = this.buf(N * F);
      this.lin = this.buf(N * F);
      this.cand = this.buf(N * 16);
    } else {
      this.phiR = o.relaxMode === 'jacobi' ? this.buf(N * F) : null;
      this.lin = this.buf(16);
      this.cand = null;
      const freeWords = Math.ceil(this.nelx / 32) * this.nely * this.nelz;
      this.freeMask = this.isPrw ? null : this.buf(freeWords * 4);
    }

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
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.DOBJ_DIRTY * 4, new Float32Array([1, 0, -1, 0, 0]));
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
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.SDS_REJ * 4, new Float32Array([0, -1]));
  }

  initDynScalesFromFy(fy) {
    const absFy = Math.max(Math.abs(fy), 1e-20);
    const scR0 = WF.pow2Floor(Math.min(1e16, Math.max(1e-16, 4.0 / absFy)));
    const scZ0 = WF.pow2Floor(Math.min(1e16, Math.max(1e-16, 4.0 / (absFy * 16.0))));
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.SC_R_CUR * 4, new Float32Array([scR0, scZ0, scZ0, scR0, scZ0, scR0, scZ0]));
  }

  setPatchLoad({ cx, cy, cz, w, wz, F }) {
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
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.SDS_REJ * 4, new Float32Array([0, -1]));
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
  opStampLoadPad() {
    const nwg = Math.max(1, Math.ceil(this.N / 256));
    const wx = Math.min(nwg, 32768), wy = Math.ceil(nwg / wx);
    return this.op3D('f3_stamppad', () => WF.stampPadShader(W3.designStruct),
      this.dpWords(), { 1: this.phi }, wx, wy, 1, { 8: this.padU });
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
    return ['restore', 'save'].map(m => this.op3D(`f3_padmove_${m}`, () => WF.padMoveShader(W3.designStruct, m),
      this.dpWords(), { 1: this.phi, 2: this.padSave }, wx, wy, 1, { 9: this.padMoveU }));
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
    const doJac0 = (mode === 'resid' && !!zTmpOut);
    const yF16 = f16Y !== null ? f16Y : (mode === 'resid' && Y === this.r && !!this.o.packL0R);
    const bF16 = f16B !== null ? f16B : (mode === 'resid' && !analyticLoad && lv.f16B);
    const zF16 = doJac0 && lv.f16X;
    const usesS = f16X || yF16 || (mode === 'resid' && !analyticLoad && bF16) || zF16;
    const binds = { 1: X, 2: Y, 4: lv.E, 5: lv.MASK };
    if (mode === 'resid' && !analyticLoad) binds[3] = B;
    if (usesS) binds[6] = this.S;
    if (doJac0) binds[7] = zTmpOut;
    const extraU = analyticLoad ? { 9: this.loadU } : null;
    const gx = Math.ceil(lv.nnx / 15), gy = Math.ceil(lv.nny / 15), gz = Math.ceil(lv.nnz / lv.bz);
    const words = [...this.gridWords(lv), ['f', omega0], ['u', 0], ['u', 0], ['u', 0]];
    const key = `f3_${mode}_${analyticLoad ? 'L' : 'B'}_j${doJac0 ? 1 : 0}_x${f16X ? 1 : 0}_y${yF16 ? 1 : 0}_b${bF16 ? 1 : 0}_z${zF16 ? 1 : 0}_e${lv.f16E ? 1 : 0}_s${scXSlot}_${scYSlot}_bz${lv.bz}_es${lv.eScale}_nu${this.o.nu}`;
    return this.op3D(key, () => WF.matvecResidShader(this.o.nu, {
      mode, analyticLoad, doJac0, bz: lv.bz,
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
    const zF16 = doUpdate && (f16Z !== null ? f16Z : (Z === this.z ? !!this.o.packL0Z : !!this.o.packP));
    const f16AE = this.usePackAE;
    const gx = Math.ceil(lv.nex / 16), gy = Math.ceil(lv.ney / 16), gz = Math.ceil(lv.nez / lv.bz);
    const words = [...this.gridWords(lv), ['u', sRZ], ['u', sPQ], ['f', 1 / (this.Cref || 1)], ['u', 0]];
    const binds = { 1: vIn, 3: lv.E, 4: lv.MASK, 7: this.AE, 8: this.PART_BIG };
    if (doUpdate) Object.assign(binds, { 2: Z, 5: this.S, 6: vOut });
    const key = `f3_vupdae_${doUpdate ? 'U' : 'E'}_z${zF16 ? 1 : 0}_e${lv.f16E ? 1 : 0}_a${f16AE ? 1 : 0}_bz${lv.bz}_nu${this.o.nu}`;
    const p1 = this.op3D(key, () => WF.vUpdateAEStatsShader(this.o.nu, {
      doUpdate, bz: lv.bz, f16Z: zF16, f16E: lv.f16E, eScale: lv.eScale,
      f16AE, aeScale: this.aeScale,
    }), words, binds, gx, gy, gz, { 9: this.loadU });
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
      if (!this.isPrw) return super.interpOp();
      return this.dop(`interp3_${this.modelTag}`,
        () => W3.elemKernel(this.designHelpersFast, `
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> E: array<f32>;`, 'E[i] = Ei(PHI[i]);'),
        { 1: this.phi, 2: this.E });
    }
    const lv0 = this.levels[0];
    return this.op(`f3_interpE16_${this.modelTag}`,
      () => WF.interpPackedEShader(W3.designStruct, this.designHelpersFast, { eScale: lv0.eScale }),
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

  // ------------------------------------------------------------------ Phase-3/4 fast design op builders
  get designHelpersFast() {
    if (this.isPrw) {
      if (this.o.prwFloor0) {
        return `
fn Ei(x: f32) -> f32 { let t = max(x, 0.0); return P.emin + (t * t) * (P.e0 - P.emin); }
fn dEi(x: f32) -> f32 { let t = max(x, 0.0); return 2.0 * t * (P.e0 - P.emin); }
fn d2Ei(x: f32) -> f32 { return select(0.0, 2.0 * (P.e0 - P.emin), x > 0.0); }
fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }
fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }
`;
      }
      return `
fn Ei(x: f32) -> f32 { return P.emin + (x * x) * (P.e0 - P.emin); }
fn dEi(x: f32) -> f32 { return 2.0 * x * (P.e0 - P.emin); }
fn d2Ei(x: f32) -> f32 { return 2.0 * (P.e0 - P.emin); }
fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }
fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }
`;
    }
    if (this.o.pen === 3) {
      return `
fn Ei(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return P.emin + (t * t * t) * (P.e0 - P.emin); }
fn dEi(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return 3.0 * (t * t) * (P.e0 - P.emin); }
fn d2Ei(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return 6.0 * t * (P.e0 - P.emin); }
fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }
fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }
`;
    }
    return this.helpers;
  }

  opGradBlurX(OUT, { sdsMask = false, doObj = false, statsBase = SL.STATS } = {}) {
    const lv0 = this.levels[0];
    const o = this.o;
    const prw = this.isPrw;
    const useMask = !prw && sdsMask;
    const usePad = this.useLoadPad;
    const f16AE = this.usePackAE;
    const f16Out = this.usePackDesign;
    const gScale = f16Out ? this.gScale : 1.0;
    const bz = Math.min(lv0.bz, 16); // keep gradBlurX Z-tile 16 for high occupancy across 2x256 XY WGs
    const gx = Math.ceil(lv0.nex / 256), gy = lv0.ney, gz = Math.ceil(lv0.nez / bz);
    const binds = { 1: this.phi, 2: this.AE, 3: OUT };
    if (useMask) binds[4] = this.freeMask;
    if (doObj) binds[5] = this.PART_BIG;
    const extraU = usePad ? { 8: this.padU } : null;
    const key = `f3_gradbx_p${o.sdsPasses}_w${o.sdsW}_m${useMask ? 1 : 0}_pd${usePad ? 1 : 0}_o${doObj ? 1 : 0}_a${f16AE ? 1 : 0}_d${f16Out ? 1 : 0}_gs${gScale}_bz${bz}_${this.modelTag}`;
    const p1 = this.op3D(key,
      () => WF.gradBlurXShader(W3.designStruct, this.designHelpersFast, {
        passes: o.sdsPasses, w: o.sdsW, sdsMask: useMask, doObj, bz,
        f16AE, aeScale: this.aeScale, f16Out, gScale, prw, usePad,
      }),
      this.dpWords(), binds, gx, gy, gz, extraU);
    if (!doObj) return [p1];
    const p2 = this.opReduceFinalFast(gx * gy * gz, prw ? [statsBase + 3, statsBase + 4, statsBase + 5, statsBase + 6] : [statsBase + 3, statsBase + 4, statsBase + 5, -1]);
    return [p1, p2];
  }

  opBlur1dWide(axis, X, Y, { fuseScale = false, sdsUseHc = false, applyFreeMask = false, applyPadMask = false } = {}) {
    const lv0 = this.levels[0];
    const o = this.o;
    const prw = this.isPrw;
    const useFreeMask = !prw && applyFreeMask;
    const usePad = !!(applyPadMask && this.useLoadPad && axis === 2 && !fuseScale);
    const f16XY = this.usePackDesign;
    const f16AE = this.usePackAE;
    const gInvScale = (f16XY && fuseScale) ? (1.0 / this.gScale) : 1.0;
    const dScale = (f16XY && fuseScale) ? this.dScale : 1.0;
    const tile = o.sdsPasses <= 8 ? 64 : 32;
    let gx, gy, gz;
    if (axis === 0) { gx = Math.ceil(lv0.nex / 256); gy = lv0.ney; gz = f16XY ? (lv0.nez >> 1) : lv0.nez; }
    else if (axis === 1) { gx = Math.ceil(lv0.nex / 32); gy = Math.ceil(lv0.ney / tile); gz = f16XY ? (lv0.nez >> 1) : lv0.nez; }
    else { gx = Math.ceil(lv0.nex / 32); gy = lv0.ney; gz = Math.ceil(lv0.nez / tile); }
    const words = this.dpWords();
    if (fuseScale) words[W3.MV_WORD] = ['f', o.sdsTau];
    const binds = { 1: X, 2: Y };
    if (fuseScale) { binds[3] = this.phi; if (sdsUseHc) binds[4] = this.AE; }
    if (useFreeMask) binds[3] = this.freeMask;
    const extraU = usePad ? { 8: this.padU } : null;
    const key = `f3_blur${axis}_p${o.sdsPasses}_w${o.sdsW}_sc${fuseScale ? 1 : 0}_hc${sdsUseHc ? 1 : 0}_fm${useFreeMask ? 1 : 0}_pd${usePad ? 1 : 0}_d${f16XY ? 1 : 0}_a${f16AE ? 1 : 0}_gi${gInvScale}_ds${dScale}_${this.modelTag}`;
    return this.op3D(key,
      () => WF.blur1dWideShader(axis, W3.designStruct, this.designHelpersFast, {
        passes: o.sdsPasses, w: o.sdsW, fuseScale, sdsUseHc, applyFreeMask: useFreeMask,
        f16XY, f16AE, aeScale: this.aeScale, gInvScale, dScale, prw, usePad,
      }),
      words, binds, gx, gy, gz, extraU);
  }

  opMmEvalSelect(D, sb) {
    const lv0 = this.levels[0];
    const prw = this.isPrw;
    const f16AE = this.usePackAE;
    const f16D = this.usePackDesign;
    const dInvScale = f16D ? (1.0 / this.dScale) : 1.0;
    const bz = Math.min(lv0.bz, 16);
    const gx = Math.ceil(lv0.nex / 16), gy = Math.ceil(lv0.ney / 16), gz = Math.ceil(lv0.nez / bz);
    const nparts = gx * gy * gz;
    const p1 = this.op3D(`f3_mmevald_a${f16AE ? 1 : 0}_d${f16D ? 1 : 0}_di${dInvScale}_bz${bz}_${this.modelTag}`,
      () => WF.mmEvalDeltaShader(W3.designStruct, this.designHelpersFast, {
        bz, f16AE, aeScale: this.aeScale, f16D, dInvScale, prw,
      }),
      this.dpWords(sb), { 1: this.phi, 2: this.AE, 3: D, 4: this.S, 5: this.PART_BIG }, gx, gy, gz);
    const fw = this.dpWords(sb);
    fw[21] = ['u', nparts];
    const p2 = this.op3D('f3_mmselfin',
      () => WF.mmSelectFinalShader(W3.designStruct),
      fw, { 1: this.PART_BIG, 2: this.S }, 1, 1, 1);
    return [p1, p2];
  }

  opSelectRelaxInterp(D, sb, { mode = 'rb0', useStep = true, writeE = true, fusePoolE1 = false } = {}) {
    const lv0 = this.levels[0];
    const lv1 = this.levels[1];
    const prw = this.isPrw;
    const usePad = this.useLoadPad;
    const f16AE = this.usePackAE;
    const f16D = this.usePackDesign;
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
    const extraU = usePad ? { 8: this.padU } : null;
    const key = `f3_sri_${mode}_st${useStep ? 1 : 0}_e${writeE ? 1 : 0}_p1${doPool1 ? 1 : 0}_pd${usePad ? 1 : 0}_a${f16AE ? 1 : 0}_d${f16D ? 1 : 0}_fe${f16E ? 1 : 0}_di${dInvScale}_bz${bz}_${this.modelTag}`;
    return this.op3D(key,
      () => WF.selectRelaxInterpShader(W3.designStruct, this.designHelpersFast, {
        mode, useStep, writeE, fusePoolE1: doPool1, bz,
        f16AE, aeScale: this.aeScale, f16D, dInvScale, f16E,
        eScale0: lv0.eScale, eScale1: lv1 ? lv1.eScale : 8192.0, prw, usePad,
      }),
      this.dpWords(sb), binds, gx, gy, gz, extraU);
  }

  opDobjFast(base = SL.STATS) {
    const lv0 = this.levels[0];
    const prw = this.isPrw;
    const bz = Math.min(lv0.bz, 16);
    const gx = Math.ceil(lv0.nex / 16), gy = Math.ceil(lv0.ney / 16), gz = Math.ceil(lv0.nez / bz);
    const p1 = this.op3D(`f3_dobj_bz${bz}_${this.modelTag}`,
      () => WF.dobjFastShader(W3.designStruct, this.designHelpersFast, { bz, prw }),
      this.dpWords(), { 1: this.phi, 2: this.PART_BIG }, gx, gy, gz);
    const p2 = this.opReduceFinalFast(gx * gy * gz, prw ? [base + 3, base + 4, base + 5, base + 6] : [base + 3, base + 4, base + 5, -1]);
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
    const f16R = (R === this.r) && !!this.o.packL0R;
    const nparts = Math.min(this.maxParts, Math.max(1, Math.ceil(lv0.nn / 256)));
    const binds = { 1: this.PART_BIG, 2: X, 3: R, 4: lv0.MASK };
    if (f16R) binds[5] = this.S;
    const p1 = this.op3D(`f3_soastats_r${f16R ? 1 : 0}`, () => WF.soaStatsShader({ f16R }), this.gridWords(lv0),
      binds, nparts, 1, 1, { 9: this.loadU });
    const p2 = this.opReduceFinalFast(nparts, [base, base + 1, base + 2, -1]);
    const dobj = (this.o.designFast || this.isPrw)
      ? this.opDobjFast(base)
      : this.opReduce('dobj', W3.designReduce.objective, [this.phi], this.N, [base + 3, base + 4, base + 5], this.dpWords());
    return [p1, p2, ...dobj];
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

  async init(phi0 = this.o.phi0) {
    this.setPhi(new Float32Array(this.N).fill(phi0));
    const zeros = new Float32Array(this.levels[0].nVec);
    this.device.queue.writeBuffer(this.vBufs[0], 0, zeros);
    this.device.queue.writeBuffer(this.vBufs[1], 0, zeros);
    this.vIdx = 0;
    this.v = this.vBufs[0];
    this.p = this.pBufs[0];
    if (!this.o.designFast) this.device.queue.writeBuffer(this.lin, 0, new Float32Array(this.N));
    this.device.queue.writeBuffer(this.S, SL.SCALE * 4, new Float32Array([1]));
    this.device.queue.writeBuffer(this.S, (SL.STATE + 48) * 4, new Float32Array([1, 0, 0]));
    if (this.lastFy !== undefined) this.initDynScalesFromFy(this.lastFy);
    this.updateLoadPad();
    this.padPrev = null; // phi was just re-initialized: nothing to restore
    if (this.useLoadPad) {
      await this.submit([{ name: 'pad', ops: this.opMovePad() }], { read: false });
      // under the initial pad there was never any design (only the uniform start value): moving away leaves void
      const e = this.device.createCommandEncoder(); e.clearBuffer(this.padSave); this.device.queue.submit([e.finish()]);
    }
    await this.rebuild();
    await this.tightSolve(1e-6, 400);
    const r = await this.submit([{ name: 's', ops: this.auditEvalOps() }]);
    this.Cref = r.S[SL.STATS];
    this.device.queue.writeBuffer(this.S, WF.SL_FAST.DOBJ_DIRTY * 4, new Float32Array([0, 0, -1, 0, 0]));
    this.progs.clear();
    this.iter = 0;
    return this.Cref;
  }

  // ------------------------------------------------------------------ MM program (fast state + Phase-3/4 design)
  mmProgram(parity = this.vIdx) {
    const key = 'mm_' + parity;
    let pr = this.progs.get(key);
    if (pr) return pr;
    const o = this.o, N = this.N;
    const lv0 = this.levels[0];
    const vIn = this.vBufs[parity], vOut = this.vBufs[1 - parity];
    const pIn = this.pBufs[parity], pOut = this.pBufs[1 - parity];
    const k = o.stateSteps;
    const usesDyn = this.usesDynScales;

    const useAdaptive2 = (k === 1 && o.adaptiveState >= 2);
    const useIndDesign = (o.designFast && (o.gateSkip || o.sdsSkipAfter > 0 || o.fuseDobj));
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
    let stats, design, update, hier;
    let designCtrlPlaceholder = -1;

    if (!o.designFast) {
      const prw = this.isPrw;
      const mtag = this.modelTag;
      const hlp = prw ? this.designHelpersFast : this.helpers;
      const ekM = (decls, body) => () => W3.elemKernel(hlp, decls, body);
      stats = prw
        ? this.opDobjFast(SL.STATS)
        : [...this.opReduce('dobj', W3.designReduce.objective, [this.phi], N, [SL.STATS + 3, SL.STATS + 4, SL.STATS + 5], this.dpWords())];
      design = [];
      const dw = [['u', this.nelx], ['u', this.nely], ['u', this.nelz], ['f', o.sdsW]];
      for (let t = 0; t < o.mmInner; t++) {
        const sb = SL.MM + 8 * t;
        if (prw) {
          design.push(this.dop(`sds_grad3_${mtag}`, ekM(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<f32>;
@group(0) @binding(4) var<storage, read_write> G: array<f32>;`, `
  ${W3.lapCode('PHI')}
  let a = AE[i];
  let e = Ei(ce); let de = dEi(ce);
  G[i] = -a * de / (e * e) + 2.0 * P.nun * ce + P.gamn * (P.eps * lap + dpsi(ce) / P.eps);`), { 1: this.phi, 2: this.AE, 4: this.dX }));
        } else {
          design.push(this.dop('sds_grad3', () => W3.sdsGradShader(this.helpers), { 1: this.phi, 2: this.AE, 4: this.dX }));
        }
        let cur = this.dX, oth = this.dY;
        const blur = () => {
          for (let p = 0; p < o.sdsPasses; p++) for (let ax = 0; ax < 3; ax++) {
            design.push(this.op('diff3_' + ax, () => W3.diff1dShader(ax), dw, { 1: cur, 2: oth }, N));
            [cur, oth] = [oth, cur];
          }
        };
        blur();
        const sw = this.dpWords(); sw[W3.MV_WORD] = ['f', o.sdsTau];
        design.push(this.op(prw ? `sds_scale3_${mtag}` : 'sds_scale3', ekM(`
@group(0) @binding(1) var<storage, read> KG: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<f32>;`, `
  let v = KG[i]; let ce = PHI[i];
  let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 0.35);
  let h = ${prw ? '2.0 * P.nun + ' : ''}P.gamn * dw / P.eps + abs(v) / max(P.mv, 1e-4) + 1e-30;
  Y[i] = -v / h;`), sw, { 1: cur, 2: oth, 3: this.phi }, N));
        [cur, oth] = [oth, cur];
        blur();
        design.push(this.dop(prw ? `dladder3_${mtag}` : 'dladder3', ekM(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> CAND: array<vec4f>;
@group(0) @binding(4) var<storage, read> S: array<f32>;`, `
  let s = vec4f(P.s0, P.s1, P.s2, P.s3) * S[126u];
  CAND[i] = ${prw ? 'vec4f(PHI[i]) + clamp(s * D[i], vec4f(-P.mv), vec4f(P.mv))' : 'clamp(vec4f(PHI[i]) + clamp(s * D[i], vec4f(-P.mv), vec4f(P.mv)), vec4f(0.0), vec4f(1.0))'};`), { 1: this.phi, 2: cur, 3: this.cand, 4: this.S }));
        if (prw) {
          const nparts = Math.min(this.maxParts, Math.max(1, Math.ceil(N / 256)));
          const p1 = this.op(`red3_mmeval_${mtag}`, () => W2.reduceShader({
            uniformStruct: W3.designStruct, helpers: hlp,
            bindings: [{ name: 'PHI' }, { name: 'AE' }, { name: 'CAND', type: 'vec4f' }, { name: 'LIN' }],
            expr: `
  let sxy = P.nex * P.ney;
  let ex = i % P.nex; let ey = (i / P.nex) % P.ney; let ez = i / sxy;
  let a = AE[i];
  let cv = CAND[i];
  var ec = vec4f(Ei(cv.x), Ei(cv.y), Ei(cv.z), Ei(cv.w));
  var edge = vec4f(0.0);
  if (ex + 1u < P.nex) { let d = cv - CAND[i + 1u]; edge += d * d; }
  if (ey + 1u < P.ney) { let d = cv - CAND[i + P.nex]; edge += d * d; }
  if (ez + 1u < P.nez) { let d = cv - CAND[i + sxy]; edge += d * d; }
  let ps = vec4f(psi(cv.x), psi(cv.y), psi(cv.z), psi(cv.w));
  c0 = a / ec + P.nun * cv * cv + P.gamn * (0.5 * P.eps * edge + ps / P.eps) + LIN[i] * cv;
  let p = PHI[i];
  var e1 = 0.0;
  if (ex + 1u < P.nex) { let d = p - PHI[i + 1u]; e1 += d * d; }
  if (ey + 1u < P.ney) { let d = p - PHI[i + P.nex]; e1 += d * d; }
  if (ez + 1u < P.nez) { let d = p - PHI[i + sxy]; e1 += d * d; }
  c1 = vec4f(a / Ei(p) + P.nun * p * p + P.gamn * (0.5 * P.eps * e1 + psi(p) / P.eps) + LIN[i] * p, 0.0, 0.0, 0.0);`,
          }), this.dpWords(), { 1: this.PART, 2: this.phi, 3: this.AE, 4: this.cand, 5: this.lin }, { wg: nparts });
          const p2 = this.op('redfinal', W2.reduceFinalShader,
            [['u', nparts], ['i', sb], ['i', sb + 1], ['i', sb + 2], ['i', sb + 3], ['i', sb + 4], ['i', -1], ['i', -1], ['i', -1]],
            { 1: this.PART, 2: this.S }, { wg: 1 });
          design.push(p1, p2);
        } else {
          design.push(...this.opReduce('mmeval', W3.designReduce.mmEval, [this.phi, this.AE, this.cand, this.lin], N, [sb, sb + 1, sb + 2, sb + 3, sb + 4], this.dpWords()));
        }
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
        for (let r = 0; r < o.relaxSteps; r++) {
          if (prw) {
            design.push(this.dop(`relax3_${mtag}`, ekM(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<f32>;
@group(0) @binding(3) var<storage, read> LIN: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;`, `
  ${W3.lapCode('PHI')}
  let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
  if (!ok) { OUT[i] = ce; return; }
  let a = AE[i]; let lin = LIN[i];
  let gq = P.gamn * P.eps; let gWell = P.gamn / P.eps;
  let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
  let gr = -a * de / (e * e) + 2.0 * P.nun * ce + lin + gWell * dpsi(ce) + gq * lap;
  let fc = a * (2.0 * de * de / (e * e * e) - d2e / (e * e));
  let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 2.0);
  let h = max(fc, 0.0) + 2.0 * P.nun + gWell * dw + 2.0 * gq * nb + 1e-30;
  let st = clamp(-gr / h, -P.mv, P.mv);
  var best = 0.0; var bv = 0.0;
  var s = st;
  for (var k = 0; k < 4; k++) {
    let x = ce + s; let d = s;
    let exv = Ei(x);
    let dComp = a * (e - exv) / (e * exv);
    let dPsi = d * (1.0 - x - ce) * (x * (1.0 - x) + ce * (1.0 - ce));
    let v = dComp + gWell * dPsi + (2.0 * P.nun * ce + lin + gq * lap) * d + (P.nun + gq * nb) * d * d;
    if (v < bv) { bv = v; best = d; }
    s *= 0.5;
  }
  OUT[i] = ce + best;`), { 1: this.phi, 2: this.AE, 3: this.lin, 4: this.phiR, 5: this.S }));
          } else {
            design.push(this.dop('relax3', () => W3.relaxShader(this.helpers), { 1: this.phi, 2: this.AE, 3: this.lin, 4: this.phiR, 5: this.S }));
          }
          design.push(this.vec('copy', this.phi, this.phiR, N));
        }
      }
      update = [this.interpOp()];
      hier = this.hierarchyOps();
    } else {
      const useSdsMask = !this.isPrw && !!o.sdsMask;
      if (useSdsMask && !this.freeMask) {
        const freeWords = Math.ceil(this.nelx / 32) * this.nely * this.nelz;
        this.freeMask = this.buf(freeWords * 4);
      }
      stats = [];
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
      design = [];
      for (let t = 0; t < o.mmInner; t++) {
        const sb = SL.MM + 8 * t;
        const isLastInner = (t === o.mmInner - 1);
        const doObjHere = o.fuseDobj && (t === 0);

        for (const op of this.opGradBlurX(this.dX, { sdsMask: useSdsMask, doObj: doObjHere })) {
          design.push(maybeInd(op, WF.IND_GROUP.SDS));
        }
        design.push(maybeInd(this.opBlur1dWide(1, this.dX, this.dY), WF.IND_GROUP.SDS));
        design.push(maybeInd(this.opBlur1dWide(2, this.dY, this.dX, { fuseScale: true, sdsUseHc: o.sdsUseHc }), WF.IND_GROUP.SDS));
        design.push(maybeInd(this.opBlur1dWide(0, this.dX, this.dY), WF.IND_GROUP.SDS));
        design.push(maybeInd(this.opBlur1dWide(1, this.dY, this.dX), WF.IND_GROUP.SDS));
        design.push(maybeInd(this.opBlur1dWide(2, this.dX, this.dY, { applyFreeMask: useSdsMask, applyPadMask: this.useLoadPad }), WF.IND_GROUP.SDS));
        for (const op of this.opMmEvalSelect(this.dY, sb)) {
          design.push(maybeInd(op, WF.IND_GROUP.SDS));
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
      update = o.relaxSteps >= 1 ? [] : [maybeInd(this.interpOp(), WF.IND_GROUP.DESIGN)];
      hier = this.hierarchyOps({ skipPool1: canFusePool1 }).map(op => maybeInd(op, WF.IND_GROUP.HIER));
    }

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
            ['u', o.mmInner], ['u', SL.MM], ['u', o.sdsSkipAfter], ['u', o.sdsRetryEvery],
            ['u', o.gateSkip ? 1 : 0], ['u', o.fuseDobj ? 1 : 0], ['u', 0], ['u', 0]],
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
}
