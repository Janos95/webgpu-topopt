// Two-level design optimization (MG/OPT style) on top of TopOpt2D.
//   fine level  : the real design (e.g. 2048x1024), one MM update per frame for detail
//   coarse level: restricted design (fine / factor), several MM updates per frame for topology changes
// Each frame (one GPU submission, no readback):
//   1. phi_H = R phi_h (block average), remember phi_H0
//   2. linear correction lin_H = P^T g_h - g_H(phi_H)  -> coarse gradient at phi_H equals the restricted fine gradient
//      (set to 0 while the fine state is not yet accurate)
//   3. nc coarse MM updates on J_H + lin_H . phi_H
//   4. phi_h += P (phi_H - phi_H0)   (bilinear interpolation of the coarse *change*, so fine detail is kept)
//   5. nf fine MM updates
// Both levels track their own displacement with one V-cycle per update (geometric multigrid inside each level).
import { TopOpt2D, SL } from './topopt2d.js';
import { WG, dirCandShader, designReduce, mmSelectShader } from './wgsl.js';

const restrictPhiShader = () => `
struct U { nexc: u32, neyc: u32, f: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PF: array<f32>;
@group(0) @binding(2) var<storage, read_write> PC: array<f32>;
@group(0) @binding(3) var<storage, read_write> PC0: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let e = g.x + g.y * nw.x * ${WG}u;
  if (e >= P.nexc * P.neyc) { return; }
  let cx = e % P.nexc; let cy = e / P.nexc; let nexf = P.nexc * P.f;
  var s = 0.0;
  for (var j = 0u; j < P.f; j++) { for (var i = 0u; i < P.f; i++) { s += PF[(cy * P.f + j) * nexf + cx * P.f + i]; } }
  let v = s / f32(P.f * P.f);
  PC[e] = v; PC0[e] = v;
}`;

// lin = ok * (sum of fine gradients over children) - g_H ; ok = fine state accurate (same test as the gate)
const linShader = () => `
struct U { nexc: u32, neyc: u32, f: u32, gslot: u32, gmax: f32, ffslot: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> GF: array<f32>;
@group(0) @binding(2) var<storage, read> GC: array<f32>;
@group(0) @binding(3) var<storage, read_write> LIN: array<f32>;
@group(0) @binding(4) var<storage, read> SF: array<f32>;
@group(0) @binding(5) var<storage, read> PF: array<f32>;
@group(0) @binding(6) var<storage, read> PC: array<f32>;
// projected gradient: components pushing against an active bound carry a KKT multiplier, not a descent direction
fn proj(p: f32, g: f32) -> f32 { return select(g, 0.0, (p <= 1e-3 && g > 0.0) || (p >= 1.0 - 1e-3 && g < 0.0)); }
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let e = g.x + g.y * nw.x * ${WG}u;
  if (e >= P.nexc * P.neyc) { return; }
  let ok = SF[P.gslot] <= P.gmax * SF[P.ffslot];
  if (!ok) { LIN[e] = 0.0; return; }
  let cx = e % P.nexc; let cy = e / P.nexc; let nexf = P.nexc * P.f;
  var s = 0.0;
  for (var j = 0u; j < P.f; j++) { for (var i = 0u; i < P.f; i++) { let k = (cy * P.f + j) * nexf + cx * P.f + i; s += proj(PF[k], GF[k]); } }
  // the coarse model then starts with gradient = restricted projected fine gradient
  let l = s - proj(PC[e], GC[e]);
  LIN[e] = select(0.0, l, abs(l) < 1e30);
}`;

// D_f = bilinear(phi_H - phi_H0) at fine cell centers
const prolongDeltaShader = () => `
struct U { nexc: u32, neyc: u32, f: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PC: array<f32>;
@group(0) @binding(2) var<storage, read> PC0: array<f32>;
@group(0) @binding(3) var<storage, read_write> PF: array<f32>;
fn d(x: i32, y: i32) -> f32 {
  let cx = clamp(x, 0, i32(P.nexc) - 1); let cy = clamp(y, 0, i32(P.neyc) - 1);
  let i = u32(cy) * P.nexc + u32(cx);
  return PC[i] - PC0[i];
}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let e = g.x + g.y * nw.x * ${WG}u;
  let nexf = P.nexc * P.f; let neyf = P.neyc * P.f;
  if (e >= nexf * neyf) { return; }
  let fx = e % nexf; let fy = e / nexf;
  // fine cell center in coarse cell-center coordinates
  let X = (f32(fx) + 0.5) / f32(P.f) - 0.5; let Y = (f32(fy) + 0.5) / f32(P.f) - 0.5;
  let x0 = i32(floor(X)); let y0 = i32(floor(Y));
  let tx = X - f32(x0); let ty = Y - f32(y0);
  let v = (1.0 - ty) * ((1.0 - tx) * d(x0, y0) + tx * d(x0 + 1, y0)) + ty * ((1.0 - tx) * d(x0, y0 + 1) + tx * d(x0 + 1, y0 + 1));
  PF[e] = v; // direction for the fine level; accepted only as far as the fine bound decreases
}`;

export class TwoLevel {
  constructor(device, nelx, nely, { factor = 8, coarseUpdates = 4, fineUpdates = 1, fineRebuildEvery = 4, opts = {} } = {}) {
    this.device = device;
    this.factor = factor; this.nc = coarseUpdates; this.nf = fineUpdates; this.fineRebuildEvery = fineRebuildEvery;
    this.fine = new TopOpt2D(device, nelx, nely, { stateSteps: 1, ...opts });
    this.coarse = new TopOpt2D(device, nelx / factor, nely / factor, { stateSteps: 1, ...opts });
    this.phiH0 = this.coarse.buf(this.coarse.N * 4);
    this.frame = 0;
  }
  async init(scene, load) {
    for (const t of [this.fine, this.coarse]) {
      t.setScene(scene);
      if (load) { const op = t.setSegmentLoad(load); await t.submit([{ name: 'l', ops: [op] }], { read: false }); }
      await t.init();
      if (load) { const op = t.setSegmentLoad(load); await t.submit([{ name: 'l', ops: [op] }], { read: false }); }
    }
    this.progs = new Map();
  }
  // returns the ops that apply a new load segment on both levels (cheap; call on every pointer move)
  loadOps(load) { return [this.fine.setSegmentLoad(load), this.coarse.setSegmentLoad(load)]; }

  program(rebuildFine) {
    const key = 'p' + rebuildFine;
    let pr = this.progs.get(key);
    if (pr) return pr;
    const F = this.fine, C = this.coarse, f = this.factor;
    const cu = [['u', C.nelx], ['u', C.nely], ['u', f], ['u', 0]];
    const o = C.o;
    const restrict = [C.op('ml_restrict', restrictPhiShader, cu, { 1: F.phi, 2: C.phi, 3: this.phiH0 }, C.N)];
    const cprog = C.mmProgram(), fprog = F.mmProgram();
    const gw = F.gateWords();
    const linWords = [['u', C.nelx], ['u', C.nely], ['u', f], gw[0], gw[1], gw[2], ['u', 0], ['u', 0]];
    const setup = [
      ...restrict,
      ...cprog.update,          // E_H from the restricted design
      ...cprog.hier,            // coarse hierarchy (cheap)
      ...C.stateOps(1),         // coarse state for the restricted design
      ...C.gradOps(C.v, C.g, C.phi),
      ...F.gradOps(F.v, F.g, F.phi),
      C.op('ml_lin', linShader, linWords, { 1: F.g, 2: C.g, 3: C.lin, 4: F.S, 5: F.phi, 6: C.phi }, C.N),
    ];
    const coarseIters = [];
    for (let k = 0; k < this.nc; k++) coarseIters.push(...cprog.state, ...cprog.stats, ...cprog.design, ...cprog.update, ...cprog.diag0);
    const prolong = [F.op('ml_prolong', prolongDeltaShader, cu, { 1: C.phi, 2: this.phiH0, 3: F.dq }, F.N)];
    // fine-level acceptance of the coarse correction: 4 step lengths along D, evaluated on the fine compliance bound
    const sb = SL.MM + 120;
    const accept = [
      F.dop('ml_dircand', dirCandShader, { 1: F.phi, 2: F.dq, 3: F.cand }),
      ...F.opReduce('mmeval', designReduce.mmEval, [F.phi, F.AE, F.cand, F.lin], F.N, [sb, sb + 1, sb + 2, sb + 3, sb + 4], F.dpWords()),
      F.dop('mmsel', mmSelectShader, { 1: F.phi, 2: F.cand, 3: F.S }, sb),
    ];
    const fineIters = [];
    for (let k = 0; k < this.nf; k++) {
      fineIters.push(...fprog.state, ...fprog.stats, ...(k === 0 ? accept : []), ...fprog.design, ...fprog.update);
      fineIters.push(...(rebuildFine && k === this.nf - 1 ? fprog.hier : fprog.diag0));
    }
    pr = [
      { name: 'ml-setup', ops: setup },
      { name: 'coarse', ops: coarseIters },
      { name: 'prolong', ops: prolong },
      { name: 'fine', ops: fineIters },
    ];
    this.progs.set(key, pr);
    return pr;
  }
  phases() {
    const rebuild = (this.frame % this.fineRebuildEvery) === this.fineRebuildEvery - 1;
    this.frame++;
    return this.program(rebuild);
  }
  // encode one frame into an existing command encoder (browser render loop)
  encodeFrame(enc, extraOps = []) {
    const ph = this.phases();
    this.fine.encode(enc, extraOps.length ? [{ name: 'load', ops: extraOps }, ...ph] : ph);
  }
  async step({ read = true } = {}) {
    const res = await this.fine.submit(this.phases(), { read });
    if (!read) return null;
    const st = this.fine.objFromS(res.S);
    st.coarseAccept = res.S[SL.MM + 125];
    return st;
  }
}

// phi_f = clamp(phi_f + D)
const addClampShader = () => `
struct U { n: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> D: array<f32>;
@group(0) @binding(2) var<storage, read_write> PF: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let e = g.x + g.y * nw.x * ${WG}u;
  if (e >= P.n) { return; }
  PF[e] = clamp(PF[e] + D[e], 0.0, 1.0);
}`;

// u_f += mask * bilinear(u_H - u_H0) at fine nodes (coarse node I sits at fine node f*I)
const prolongUShader = () => `
struct U { nexc: u32, neyc: u32, f: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> UC: array<f32>;
@group(0) @binding(2) var<storage, read> UC0: array<f32>;
@group(0) @binding(3) var<storage, read_write> UF: array<f32>;
@group(0) @binding(4) var<storage, read> FR: array<f32>;
@group(0) @binding(5) var<storage, read> SC: array<f32>;
fn du(I: u32, J: u32) -> vec2f {
  let n = 2u * (J * (P.nexc + 1u) + I);
  return vec2f(UC[n] - UC0[n], UC[n + 1u] - UC0[n + 1u]);
}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let n = g.x + g.y * nw.x * ${WG}u;
  let nnx = P.nexc * P.f + 1u; let nny = P.neyc * P.f + 1u;
  if (n >= nnx * nny) { return; }
  // only transfer when the coarse state itself is accurate (relative energy error <= 1e-3)
  if (!(SC[0] <= 1e-3 * SC[${SL.STATS}u])) { return; }
  let ix = n % nnx; let iy = n / nnx;
  let I0 = min(ix / P.f, P.nexc - 1u); let J0 = min(iy / P.f, P.neyc - 1u);
  let tx = f32(ix - I0 * P.f) / f32(P.f); let ty = f32(iy - J0 * P.f) / f32(P.f);
  let v = (1.0 - ty) * ((1.0 - tx) * du(I0, J0) + tx * du(I0 + 1u, J0)) + ty * ((1.0 - tx) * du(I0, J0 + 1u) + tx * du(I0 + 1u, J0 + 1u));
  UF[2u * n] += v.x * FR[2u * n]; UF[2u * n + 1u] += v.y * FR[2u * n + 1u];
}`;

// Cascadic two-level coupling for interaction: the coarse design evolves on its own (fast topology changes);
// its per-frame change is interpolated and added to the fine design, which polishes detail with its own MM updates.
// When the coarse level has converged its change is zero and the fine level is left alone to sharpen.
export class Cascade extends TwoLevel {
  program(rebuildFine) {
    const key = 'c' + rebuildFine;
    let pr = this.progs.get(key);
    if (pr) return pr;
    const F = this.fine, C = this.coarse, f = this.factor;
    const cu = [['u', C.nelx], ['u', C.nely], ['u', f], ['u', 0]];
    const cprog = C.mmProgram(), fprog = F.mmProgram();
    if (!this.vH0) this.vH0 = C.buf(C.levels[0].ndof * 4);
    const coarseIters = [C.vec('copy', this.phiH0, C.phi, C.N), C.vec('copy', this.vH0, C.v, C.levels[0].ndof)];
    for (let k = 0; k < this.nc; k++) {
      coarseIters.push(...cprog.state, ...cprog.stats, ...cprog.design, ...cprog.update);
      coarseIters.push(...(k === this.nc - 1 ? cprog.hier : cprog.diag0));
    }
    const prolong = [
      F.op('ml_prolong', prolongDeltaShader, cu, { 1: C.phi, 2: this.phiH0, 3: F.dq }, F.N),
      F.op('ml_add', addClampShader, [['u', F.N]], { 1: F.dq, 2: F.phi }, F.N),
      // the displacement follows the same coarse change (2D elasticity is scale invariant: same F, same u)
      F.op('ml_prolong_u', prolongUShader, cu, { 1: C.v, 2: this.vH0, 3: F.v, 4: F.FR, 5: C.S }, F.levels[0].nn),
      ...fprog.update, ...fprog.diag0,
    ];
    const fineIters = [];
    for (let k = 0; k < this.nf; k++) {
      fineIters.push(...fprog.state, ...fprog.stats, ...fprog.design, ...fprog.update);
      fineIters.push(...(rebuildFine && k === this.nf - 1 ? fprog.hier : fprog.diag0));
    }
    pr = [{ name: 'coarse', ops: coarseIters }, { name: 'prolong', ops: prolong }, { name: 'fine', ops: fineIters }];
    this.progs.set(key, pr);
    return pr;
  }
  async step({ read = true } = {}) {
    const res = await this.fine.submit(this.phases(), { read });
    return read ? this.fine.objFromS(res.S) : null;
  }
}

// Single fine level with the same interface as the multilevel drivers (used by the demo).
// Each frame runs `updates` MM design updates (Helmholtz-preconditioned, one V-cycle each).
export class SingleLevel {
  constructor(device, nelx, nely, { updates = 2, opts = {} } = {}) {
    this.fine = new TopOpt2D(device, nelx, nely, { stateSteps: 1, ...opts });
    this.updates = updates;
  }
  async init(scene, load) {
    const t = this.fine;
    t.setScene(scene);
    await t.submit([{ name: 'l', ops: [t.setSegmentLoad(load)] }], { read: false });
    await t.init();
  }
  loadOps(load) { return [this.fine.setSegmentLoad(load)]; }
  phases() {
    const ph = [];
    for (let k = 0; k < this.updates; k++) { ph.push(...this.fine.phasesMM()); this.fine.iter++; }
    return ph;
  }
  encodeFrame(enc, extraOps = []) {
    const ph = this.phases();
    this.fine.encode(enc, extraOps.length ? [{ name: 'load', ops: extraOps }, ...ph] : ph);
  }
}
