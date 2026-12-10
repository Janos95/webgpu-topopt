// Fast f32 / Z-paired f16 WGSL kernels for 3D Q1 phase-field topology optimization (Phases 1, 3, 4).
// Design goals:
//   - Works on standard requestDevice3D (no shader-f16, no subgroups required, <= 16 KiB workgroup storage, <= 8 storage buffers/stage).
//   - Padded SoA nodal vectors: 3 contiguous planes [x | y | z] with X-stride aligned to 16 floats.
//   - Optional Z-paired f16 storage via pack2x16float/unpack2x16float on u32 arrays with exact power-of-2 dynamic scaling.
//     Input reads use lean direct Z-pair loads (hitting L1 cache on odd Z-slices with zero extra register pressure);
//     output writes buffer only the single even-Z slice in registers before packing the Z-pair.
//   - Compact 4-bit/node Dirichlet mask (8 nodes per u32, ~17 MB at 512^3, L2-resident).
//   - Exact Walsh-Hadamard modal K0 (195 FLOPs/elem apply, 143 FLOPs/elem energy, exact fp32 translation invariance).
//   - On-the-fly exact 3x3 block-diagonal inverse from 8 incident element stiffnesses (no BI buffer).
//   - Phase-4 fusions:
//       * fuseJac0='resid': fuses L0 jac0 pre-smooth into matvecResid (writes r0 + zTmp0 in one pass).
//       * fuseJac0='onfly': computes pre-smooth on the fly inside residRestrict & blkJacobiProlong (eliminates jac0 + zTmp).
//       * fuseCgEnergy: fused cgXpbyDot + energyDot with ping-pong pBufs (skips PIN & R reads when beta == 0).
//       * fusePoolE: fused poolE(L0 -> L1) inside selectRelaxInterp.
//   - Rediscretized arithmetic-mean coarse E pooling + optimized packed lower-triangle Cholesky on coarsest level.

export const WG = 256;

export const SL_FAST = {
  DOBJ_DIRTY: 160,
  SDS_REJ: 161,
  SDS_CD: 162,
  STATE2_RAN: 163,
  SDS_RAN: 164,
  // Phase-4 dynamic power-of-2 f16 scale slots (stored in S so audits auto-save/restore them)
  SC_R_CUR: 168,
  SC_Z_CUR: 169,
  SC_P_IN: 170,
  SC_R_NXT: 171,
  SC_Z_NXT: 172,
  SC_R_OPEN: 173,
  SC_Z_OPEN: 174,
};

export const IND_GROUP = {
  SDS: 0,
  DESIGN: 1,
  DOBJ: 2,
  HIER: 3,
  STATE2: 4,
};

export function pow2Floor(x) {
  if (!(x > 0) || !Number.isFinite(x)) return 1.0;
  return 2 ** Math.floor(Math.log2(x));
}

export function elasticityConstants(nu) {
  const lam = nu / ((1 + nu) * (1 - 2 * nu));
  const mu = 1 / (2 * (1 + nu));
  return {
    lam,
    mu,
    kLam16: lam / 16,
    k2Mu16: (2 * mu) / 16,
    kMu16: mu / 16,
    kB1: (lam + 3 * mu) / 48,
    kB2: lam / 48,
    kS2: mu / 48,
    kXyz: (lam + 4 * mu) / 144,
    d0Blk: (lam + 4 * mu) / 9,
    c0Blk: (lam + mu) / 12,
  };
}

const F16_HELPERS = /* wgsl */`
fn pack2f16(a: f32, b: f32, sc: f32) -> u32 {
  return pack2x16float(clamp(vec2f(a, b) * sc, vec2f(-65504.0), vec2f(65504.0)));
}
fn pack2f16v(v: vec2f, sc: f32) -> u32 {
  return pack2x16float(clamp(v * sc, vec2f(-65504.0), vec2f(65504.0)));
}
fn pow2ScaleFromMax(tgt: f32, maxVal: f32, prevSc: f32) -> f32 {
  if (maxVal <= 1e-30) { return prevSc; }
  let raw = clamp(tgt / maxVal, 1e-16, 1e16);
  return bitcast<f32>(bitcast<u32>(raw) & 0x7f800000u);
}
`;

function hadamardCode(nu) {
  const c = elasticityConstants(nu);
  return /* wgsl */`
const K_LAM16: f32 = ${c.kLam16.toPrecision(9)};
const K_2MU16: f32 = ${c.k2Mu16.toPrecision(9)};
const K_MU16:  f32 = ${c.kMu16.toPrecision(9)};
const K_B1:    f32 = ${c.kB1.toPrecision(9)};
const K_B2:    f32 = ${c.kB2.toPrecision(9)};
const K_S2:    f32 = ${c.kS2.toPrecision(9)};
const K_XYZ:   f32 = ${c.kXyz.toPrecision(9)};
const D0_BLK:  f32 = ${c.d0Blk.toPrecision(9)};
const C0_BLK:  f32 = ${c.c0Blk.toPrecision(9)};

struct F8 { f0: vec3f, f1: vec3f, f2: vec3f, f3: vec3f, f4: vec3f, f5: vec3f, f6: vec3f, f7: vec3f };

fn nodeMask(MASK: ptr<storage, array<u32>, read>, ix: u32, iy: u32, iz: u32, nnx: u32, nny: u32) -> vec3f {
  let ms = (nnx + 7u) >> 3u;
  let w = (*MASK)[(iz * nny + iy) * ms + (ix >> 3u)];
  let b = (w >> ((ix & 7u) * 4u)) & 7u;
  return vec3f(f32(b & 1u), f32((b >> 1u) & 1u), f32((b >> 2u) & 1u));
}

fn hadamardApply(u0: vec3f, u1: vec3f, u2: vec3f, u3: vec3f, u4: vec3f, u5: vec3f, u6: vec3f, u7: vec3f, Ee: f32) -> F8 {
  let d1 = u1 - u0; let d2 = u2 - u0; let d3 = u3 - u0;
  let d4 = u4 - u0; let d5 = u5 - u0; let d6 = u6 - u0; let d7 = u7 - u0;
  let t2 = d2 + d3; let t3 = d3 - d2;
  let t4 = d4 + d5; let t5 = d5 - d4;
  let t6 = d6 + d7; let t7 = d7 - d6;
  let s0 = d1 + t2; let s2 = t2 - d1; let s1 = d1 + t3; let s3 = t3 - d1;
  let s4 = t4 + t6; let s6 = t6 - t4; let s5 = t5 + t7; let s7 = t7 - t5;
  let mx   = s1 + s5;
  let my   = s2 + s6;
  let mxy  = s3 + s7;
  let mz   = s4 - s0;
  let mxz  = s5 - s1;
  let myz  = s6 - s2;
  let mxyz = s7 - s3;

  let e_lam16 = Ee * K_LAM16;
  let e_2mu16 = Ee * K_2MU16;
  let e_mu16  = Ee * K_MU16;
  let e_b1    = Ee * K_B1;
  let e_b2    = Ee * K_B2;
  let e_s2    = Ee * K_S2;
  let e_xyz   = Ee * K_XYZ;

  let div_lin = e_lam16 * (mx.x + my.y + mz.z);
  let sh_xy = e_mu16 * (mx.y + my.x);
  let sh_xz = e_mu16 * (mx.z + mz.x);
  let sh_yz = e_mu16 * (my.z + mz.y);
  let fx = vec3f(e_2mu16 * mx.x + div_lin, sh_xy, sh_xz);
  let fy = vec3f(sh_xy, e_2mu16 * my.y + div_lin, sh_yz);
  let fz = vec3f(sh_xz, sh_yz, e_2mu16 * mz.z + div_lin);

  let s_sh = e_s2 * (mxy.z + mxz.y + myz.x);
  let fxy = vec3f(e_b1 * mxy.x + e_b2 * myz.z, e_b1 * mxy.y + e_b2 * mxz.z, e_s2 * mxy.z + s_sh);
  let fxz = vec3f(e_b1 * mxz.x + e_b2 * myz.y, e_s2 * mxz.y + s_sh, e_b1 * mxz.z + e_b2 * mxy.y);
  let fyz = vec3f(e_s2 * myz.x + s_sh, e_b1 * myz.y + e_b2 * mxz.x, e_b1 * myz.z + e_b2 * mxy.x);
  let fxyz = e_xyz * mxyz;

  let r0 = -fz;        let r4 = fz;
  let r1 = fx - fxz;   let r5 = fx + fxz;
  let r2 = fy - fyz;   let r6 = fy + fyz;
  let r3 = fxy - fxyz; let r7 = fxy + fxyz;
  let q0 = r0 - r2; let q2 = r0 + r2; let q1 = r1 - r3; let q3 = r1 + r3;
  let q4 = r4 - r6; let q6 = r4 + r6; let q5 = r5 - r7; let q7 = r5 + r7;
  return F8(q0 - q1, q0 + q1, q2 - q3, q2 + q3, q4 - q5, q4 + q5, q6 - q7, q6 + q7);
}

fn hadamardEnergy(u0: vec3f, u1: vec3f, u2: vec3f, u3: vec3f, u4: vec3f, u5: vec3f, u6: vec3f, u7: vec3f) -> f32 {
  let d1 = u1 - u0; let d2 = u2 - u0; let d3 = u3 - u0;
  let d4 = u4 - u0; let d5 = u5 - u0; let d6 = u6 - u0; let d7 = u7 - u0;
  let t2 = d2 + d3; let t3 = d3 - d2;
  let t4 = d4 + d5; let t5 = d5 - d4;
  let t6 = d6 + d7; let t7 = d7 - d6;
  let s0 = d1 + t2; let s2 = t2 - d1; let s1 = d1 + t3; let s3 = t3 - d1;
  let s4 = t4 + t6; let s6 = t6 - t4; let s5 = t5 + t7; let s7 = t7 - t5;
  let mx   = s1 + s5;
  let my   = s2 + s6;
  let mxy  = s3 + s7;
  let mz   = s4 - s0;
  let mxz  = s5 - s1;
  let myz  = s6 - s2;
  let mxyz = s7 - s3;

  let div = mx.x + my.y + mz.z;
  var e = K_2MU16 * (mx.x*mx.x + my.y*my.y + mz.z*mz.z) + K_LAM16 * div * div;
  let sxy = mx.y + my.x; let sxz = mx.z + mz.x; let syz = my.z + mz.y;
  e += K_MU16 * (sxy*sxy + sxz*sxz + syz*syz);
  e += K_B1 * (mxy.x*mxy.x + mxy.y*mxy.y + mxz.x*mxz.x + mxz.z*mxz.z + myz.y*myz.y + myz.z*myz.z);
  e += 2.0 * K_B2 * (mxy.x*myz.z + mxy.y*mxz.z + mxz.x*myz.y);
  let ss = mxy.z + mxz.y + myz.x;
  e += K_S2 * (mxy.z*mxy.z + mxz.y*mxz.y + myz.x*myz.x + ss*ss);
  e += K_XYZ * dot(mxyz, mxyz);
  return e;
}

fn solveBlock3x3(e0: f32, e1: f32, e2: f32, e3: f32, e4: f32, e5: f32, e6: f32, e7: f32, r: vec3f, mask: vec3f) -> vec3f {
  let d   = D0_BLK * (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7);
  let bxy = C0_BLK * ((e0 - e1 - e2 + e3) + (e4 - e5 - e6 + e7));
  let bxz = C0_BLK * ((e0 - e1 + e2 - e3) - (e4 - e5 + e6 - e7));
  let byz = C0_BLK * ((e0 + e1 - e2 - e3) - (e4 + e5 - e6 - e7));
  let A = select(1.0, d, mask.x > 0.5);
  let D = select(1.0, d, mask.y > 0.5);
  let F = select(1.0, d, mask.z > 0.5);
  let B = bxy * mask.x * mask.y;
  let C = bxz * mask.x * mask.z;
  let E = byz * mask.y * mask.z;
  let c00 = D * F - E * E;
  let c01 = C * E - B * F;
  let c02 = B * E - C * D;
  let det = A * c00 + B * c01 + C * c02;
  if (abs(det) > 1e-9 * abs(A * D * F) && A > 0.0) {
    let invDet = 1.0 / det;
    let c11 = A * F - C * C;
    let c12 = B * C - A * E;
    let c22 = A * D - B * B;
    return vec3f(
      c00 * r.x + c01 * r.y + c02 * r.z,
      c01 * r.x + c11 * r.y + c12 * r.z,
      c02 * r.x + c12 * r.y + c22 * r.z
    ) * invDet * mask;
  }
  return vec3f(
    select(0.0, r.x / A, A > 1e-30),
    select(0.0, r.y / D, D > 1e-30),
    select(0.0, r.z / F, F > 1e-30)
  ) * mask;
}
`;
}

const LOAD_UNIFORM = /* wgsl */`
struct LoadU {
  nnx: u32, nny: u32, nnz: u32, iy: u32,
  ix0: u32, ix1: u32, iz0: u32, iz1: u32,
  fy: f32, p0: u32, p1: u32, p2: u32,
};
@group(0) @binding(9) var<uniform> L: LoadU;
fn loadAt(ix: u32, iy: u32, iz: u32) -> vec3f {
  let on = (iy == L.iy && ix >= L.ix0 && ix <= L.ix1 && iz >= L.iz0 && iz <= L.iz1);
  return vec3f(0.0, select(0.0, L.fy, on), 0.0);
}
`;

function elemELoaderCode(f16E, eScale, nexExpr = 'P.nex', neyExpr = 'P.ney', nezExpr = 'P.nez') {
  const invE = (1 / eScale).toPrecision(9);
  if (!f16E) {
    return /* wgsl */`
fn ldE(ex: i32, ey: i32, ez: i32) -> f32 {
  if (ex < 0 || ex >= i32(${nexExpr}) || ey < 0 || ey >= i32(${neyExpr}) || ez < 0 || ez >= i32(${nezExpr})) { return 0.0; }
  return E[(u32(ez) * ${neyExpr} + u32(ey)) * ${nexExpr} + u32(ex)];
}
`;
  }
  return /* wgsl */`
const E_INV_SC: f32 = ${invE};
fn ldE(ex: i32, ey: i32, ez: i32) -> f32 {
  if (ex < 0 || ex >= i32(${nexExpr}) || ey < 0 || ey >= i32(${neyExpr}) || ez < 0 || ez >= i32(${nezExpr})) { return 0.0; }
  let pair = unpack2x16float(E[((u32(ez) >> 1u) * ${neyExpr} + u32(ey)) * ${nexExpr} + u32(ex)]);
  return select(pair.x, pair.y, (u32(ez) & 1u) != 0u) * E_INV_SC;
}
fn ldEPair(ex: i32, ey: i32, ezEven: i32) -> vec2f {
  if (ex < 0 || ex >= i32(${nexExpr}) || ey < 0 || ey >= i32(${neyExpr}) || ezEven < 0 || ezEven >= i32(${nezExpr})) { return vec2f(0.0); }
  return unpack2x16float(E[((u32(ezEven) >> 1u) * ${neyExpr} + u32(ey)) * ${nexExpr} + u32(ex)]) * E_INV_SC;
}
`;
}

// Lean direct Z-paired or f32 nodal loader (zero extra live registers; hits L1 cache on odd Z-slice!)
function leanNodeLoadFn(fnName, bufName, f16, nnxExpr = 'P.nnx', nnyExpr = 'P.nny', nnzExpr = 'P.nnz', strideExpr = 'P.stride', nPlaneExpr = 'P.nPlane') {
  if (!f16) {
    return /* wgsl */`
fn ${fnName}(ix: i32, iy: i32, iz: i32) -> vec3f {
  if (ix < 0 || ix >= i32(${nnxExpr}) || iy < 0 || iy >= i32(${nnyExpr}) || iz < 0 || iz >= i32(${nnzExpr})) { return vec3f(0.0); }
  let idx = (u32(iz) * ${nnyExpr} + u32(iy)) * ${strideExpr} + u32(ix);
  return vec3f(${bufName}[idx], ${bufName}[idx + ${nPlaneExpr}], ${bufName}[idx + 2u * ${nPlaneExpr}]);
}
`;
  }
  return /* wgsl */`
fn ${fnName}(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
  if (ix < 0 || ix >= i32(${nnxExpr}) || iy < 0 || iy >= i32(${nnyExpr}) || iz < 0 || iz >= i32(${nnzExpr})) { return vec3f(0.0); }
  let pidx = ((u32(iz) >> 1u) * ${nnyExpr} + u32(iy)) * ${strideExpr} + u32(ix);
  let px = unpack2x16float(${bufName}[pidx]);
  let py = unpack2x16float(${bufName}[pidx + nPlaneP]);
  let pz = unpack2x16float(${bufName}[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
}
`;
}

// ---------------------------------------------------------------------------
// 1. 2.5D Sliding-Z 16x16 Hadamard Matvec / Residual (+ optional fused Jac0 pre-smooth -> ZTMP!)
//    mode: 'matvec' -> Y = M * (K (M * X))
//          'resid'  -> Y = M * (B - K (M * X))  [+ optional ZTMP = omega0 * D^-1(E, M) * Y]
//    SMEM: 13.1 KB (or 15.1 KB with doJac0 <= 16 KiB). Storage buffers <= 7.
// ---------------------------------------------------------------------------
export function matvecResidShader(nu, {
  mode = 'matvec', analyticLoad = false, doJac0 = false, bz = 16,
  f16X = false, f16Y = false, f16B = false, f16Z = false, f16E = false, eScale = 16384.0,
  scXSlot = SL_FAST.SC_P_IN, scYSlot = SL_FAST.SC_R_CUR, scBSlot = SL_FAST.SC_R_CUR, scZSlot = SL_FAST.SC_Z_CUR,
  bScaleMul = 1.0,
} = {}) {
  const usesB = mode === 'resid' && !analyticLoad;
  const usesL = mode === 'resid' && analyticLoad;
  const usesS = f16X || f16Y || (usesB && f16B) || (doJac0 && f16Z);
  const invE = (1 / eScale).toPrecision(9);
  const anyF16Node = f16X || f16Y || (usesB && f16B) || (doJac0 && f16Z);
  return /* wgsl */`
struct GridU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega0: f32, p0: u32, p1: u32, p2: u32,
};
@group(0) @binding(0) var<uniform> P: GridU;
@group(0) @binding(1) var<storage, read> X: array<${f16X ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read_write> Y: array<${f16Y ? 'u32' : 'f32'}>;
${usesB ? `@group(0) @binding(3) var<storage, read> B: array<${f16B ? 'u32' : 'f32'}>;` : ''}
@group(0) @binding(4) var<storage, read> E: array<${f16E ? 'u32' : 'f32'}>;
@group(0) @binding(5) var<storage, read> MASK: array<u32>;
${usesS ? '@group(0) @binding(6) var<storage, read> S: array<f32>;' : ''}
${doJac0 ? `@group(0) @binding(7) var<storage, read_write> ZTMP: array<${f16Z ? 'u32' : 'f32'}>;` : ''}
${usesL ? LOAD_UNIFORM : ''}
${F16_HELPERS}
${hadamardCode(nu)}
${leanNodeLoadFn('loadXRaw', 'X', f16X)}
${usesB ? leanNodeLoadFn('loadBRaw', 'B', f16B) : ''}

var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
var<workgroup> sh1x: array<f32, 256>;
var<workgroup> sh1y: array<f32, 256>;
var<workgroup> sh1z: array<f32, 256>;
var<workgroup> sh2x: array<f32, 256>;
var<workgroup> sh2y: array<f32, 256>;
var<workgroup> sh2z: array<f32, 256>;
${doJac0 ? 'var<workgroup> shE: array<vec2f, 256>;' : ''}

fn loadNode(ix: i32, iy: i32, iz: i32${f16X ? ', nPlaneP: u32, invScX: f32' : ''}) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
  return loadXRaw(ix, iy, iz${f16X ? ', nPlaneP, invScX' : ''}) * m;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 15u); let by = i32(wid.y * 15u);
  let bz0 = i32(wid.z * ${bz}u); let bz1 = min(bz0 + ${bz}, i32(P.nnz));
  let ex = bx - 1 + i32(lx); let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nex) && ey >= 0 && ey < i32(P.ney));
  let eXY = u32(max(ey, 0)) * P.nex + u32(max(ex, 0));
  let eSlice = P.nex * P.ney;
  ${anyF16Node ? 'let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);' : ''}
  ${f16X ? `let invScX = 1.0 / max(S[${scXSlot}u], 1e-30);` : ''}
  ${f16Y ? `let scY = S[${scYSlot}u] * ${bScaleMul.toPrecision(9)};` : ''}
  ${usesB && f16B ? `let invScB = 1.0 / max(S[${scBSlot}u] * ${bScaleMul.toPrecision(9)}, 1e-30);` : ''}
  ${doJac0 && f16Z ? `let scZ = S[${scZSlot}u];` : ''}

  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);

  {
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1${f16X ? ', nPlaneP, invScX' : ''});
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1${f16X ? ', nPlaneP, invScX' : ''});
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }
  workgroupBarrier();

  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
  ${doJac0 ? 'var prevE = 0.0;' : ''}
  var curSlot = 0u;
  ${f16Y ? 'var yEven = vec3f(0.0);' : ''}
  ${doJac0 && f16Z ? 'var zEven = vec3f(0.0);' : ''}

  for (var ez = bz0 - 1; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    {
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, ez + 1${f16X ? ', nPlaneP, invScX' : ''});
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, ez + 1${f16X ? ', nPlaneP, invScX' : ''});
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }
    workgroupBarrier();

    var f0 = vec3f(0.0); var f1 = vec3f(0.0); var f2 = vec3f(0.0); var f3 = vec3f(0.0);
    var nf4 = vec3f(0.0); var nf5 = vec3f(0.0); var nf6 = vec3f(0.0); var nf7 = vec3f(0.0);
    var curE = 0.0;
    if (validXY && ez >= 0 && ez < i32(P.nez)) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      ${f16E ? `
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      curE = select(ep.x, ep.y, (ez & 1) != 0) * ${invE};
      ` : 'curE = E[u32(ez) * eSlice + eXY];'}
      let F = hadamardApply(
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]), curE);
      f0 = F.f0; f1 = F.f1; f2 = F.f2; f3 = F.f3;
      nf4 = F.f4; nf5 = F.f5; nf6 = F.f6; nf7 = F.f7;
    }

    if (ez >= bz0) {
      let p0 = f0 + pf4; let p1 = f1 + pf5; let p2 = f2 + pf6; let p3 = f3 + pf7;
      sh1x[lidx] = p1.x; sh1y[lidx] = p1.y; sh1z[lidx] = p1.z;
      sh2x[lidx] = p3.x; sh2y[lidx] = p3.y; sh2z[lidx] = p3.z;
      ${doJac0 ? 'shE[lidx] = vec2f(curE, prevE);' : ''}
      workgroupBarrier();
      var rowBot = p0; var rowTop = p2;
      ${doJac0 ? 'var e15 = vec2f(0.0);' : ''}
      if (lx >= 1u) {
        let lm = lidx - 1u;
        rowBot += vec3f(sh1x[lm], sh1y[lm], sh1z[lm]);
        rowTop += vec3f(sh2x[lm], sh2y[lm], sh2z[lm]);
        ${doJac0 ? 'e15 = shE[lm];' : ''}
      }
      workgroupBarrier();
      sh1x[lidx] = rowTop.x; sh1y[lidx] = rowTop.y; sh1z[lidx] = rowTop.z;
      ${doJac0 ? 'shE[lidx] = vec2f(curE, e15.x); sh2x[lidx] = prevE; sh2y[lidx] = e15.y;' : ''}
      workgroupBarrier();
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u); let oy = by + i32(ly - 1u);
        if (ox < i32(P.nnx) && oy < i32(P.nny)) {
          let ym = lidx - 16u;
          let a = rowBot + vec3f(sh1x[ym], sh1y[ym], sh1z[ym]);
          let m = nodeMask(&MASK, u32(ox), u32(oy), u32(ez), P.nnx, P.nny);
          ${mode === 'matvec'
            ? 'let out = a * m;'
            : usesL
              ? 'let out = (loadAt(u32(ox), u32(oy), u32(ez)) - a) * m;'
              : `let out = (loadBRaw(ox, oy, ez${f16B ? ', nPlaneP, invScB' : ''}) - a) * m;`}
          ${f16Y ? `
          if ((ez & 1) == 0) {
            yEven = out;
            if (ez + 1 == i32(P.nnz)) {
              let pidx = ((u32(ez) >> 1u) * P.nny + u32(oy)) * P.stride + u32(ox);
              Y[pidx] = pack2f16(out.x, 0.0, scY);
              Y[pidx + nPlaneP] = pack2f16(out.y, 0.0, scY);
              Y[pidx + 2u * nPlaneP] = pack2f16(out.z, 0.0, scY);
            }
          } else {
            let pidx = ((u32(ez) >> 1u) * P.nny + u32(oy)) * P.stride + u32(ox);
            Y[pidx] = pack2f16(yEven.x, out.x, scY);
            Y[pidx + nPlaneP] = pack2f16(yEven.y, out.y, scY);
            Y[pidx + 2u * nPlaneP] = pack2f16(yEven.z, out.z, scY);
          }
          ` : `
          let outIdx = (u32(ez) * P.nny + u32(oy)) * P.stride + u32(ox);
          Y[outIdx] = out.x;
          Y[outIdx + P.nPlane] = out.y;
          Y[outIdx + 2u * P.nPlane] = out.z;
          `}
          ${doJac0 ? `
          let e23 = shE[ym];
          let z0 = P.omega0 * solveBlock3x3(curE, e15.x, e23.x, e23.y, prevE, e15.y, sh2x[ym], sh2y[ym], out, m);
          ${f16Z ? `
          if ((ez & 1) == 0) {
            zEven = z0;
            if (ez + 1 == i32(P.nnz)) {
              let pidxZ = ((u32(ez) >> 1u) * P.nny + u32(oy)) * P.stride + u32(ox);
              ZTMP[pidxZ] = pack2f16(z0.x, 0.0, scZ);
              ZTMP[pidxZ + nPlaneP] = pack2f16(z0.y, 0.0, scZ);
              ZTMP[pidxZ + 2u * nPlaneP] = pack2f16(z0.z, 0.0, scZ);
            }
          } else {
            let pidxZ = ((u32(ez) >> 1u) * P.nny + u32(oy)) * P.stride + u32(ox);
            ZTMP[pidxZ] = pack2f16(zEven.x, z0.x, scZ);
            ZTMP[pidxZ + nPlaneP] = pack2f16(zEven.y, z0.y, scZ);
            ZTMP[pidxZ + 2u * nPlaneP] = pack2f16(zEven.z, z0.z, scZ);
          }
          ` : `
          let zIdx = (u32(ez) * P.nny + u32(oy)) * P.stride + u32(ox);
          ZTMP[zIdx] = z0.x;
          ZTMP[zIdx + P.nPlane] = z0.y;
          ZTMP[zIdx + 2u * P.nPlane] = z0.z;
          `}
          ` : ''}
        }
      }
    } else {
      workgroupBarrier();
    }
    pf4 = nf4; pf5 = nf5; pf6 = nf6; pf7 = nf7;
    ${doJac0 ? 'prevE = curE;' : ''}
    curSlot = nxtSlot;
  }
}`;
}

// ---------------------------------------------------------------------------
// 2. First Pre-Smooth from Zero Initial Guess: Y = omega * D^-1(E, MASK) * B
//    Supports f32 or Z-paired f16 (each thread processes Z-pair 2*wid.z, 2*wid.z+1 when f16).
// ---------------------------------------------------------------------------
export function jac0Shader(nu, {
  f16B = false, f16Y = false, f16E = false, eScale = 16384.0,
  scBSlot = SL_FAST.SC_R_CUR, scYSlot = SL_FAST.SC_Z_CUR, bScaleMul = 1.0,
} = {}) {
  const usesPairZ = f16B || f16Y;
  const usesS = f16B || f16Y;
  return /* wgsl */`
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32, nnyC: u32, strideC: u32, nPlaneC: u32,
  omega0: f32, nnzC: u32, p2: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
@group(0) @binding(1) var<storage, read> B: array<${f16B ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read> E: array<${f16E ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<${f16Y ? 'u32' : 'f32'}>;
${usesS ? '@group(0) @binding(5) var<storage, read> S: array<f32>;' : ''}
${F16_HELPERS}
${hadamardCode(nu)}
${elemELoaderCode(f16E, eScale)}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let ix = i32(wid.x * 16u + lid.x);
  let iy = i32(wid.y * 16u + lid.y);
  ${usesPairZ ? `
  let zp = wid.z;
  let iz0 = i32(zp * 2u);
  if (ix >= i32(P.nnx) || iy >= i32(P.nny) || iz0 >= i32(P.nnz)) { return; }
  let has1 = (iz0 + 1 < i32(P.nnz));
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
  ${f16B ? `let invScB = 1.0 / max(S[${scBSlot}u] * ${bScaleMul.toPrecision(9)}, 1e-30);` : ''}
  ${f16Y ? `let scY = S[${scYSlot}u];` : ''}
  let pidx = (zp * P.nny + u32(iy)) * P.stride + u32(ix);
  ${f16B ? `
  let bxP = unpack2x16float(B[pidx]) * invScB;
  let byP = unpack2x16float(B[pidx + nPlaneP]) * invScB;
  let bzP = unpack2x16float(B[pidx + 2u * nPlaneP]) * invScB;
  let b0 = vec3f(bxP.x, byP.x, bzP.x);
  let b1 = vec3f(bxP.y, byP.y, bzP.y);
  ` : `
  let idx0 = (u32(iz0) * P.nny + u32(iy)) * P.stride + u32(ix);
  let b0 = vec3f(B[idx0], B[idx0 + P.nPlane], B[idx0 + 2u * P.nPlane]);
  var b1 = vec3f(0.0);
  if (has1) {
    let idx1 = idx0 + P.nny * P.stride;
    b1 = vec3f(B[idx1], B[idx1 + P.nPlane], B[idx1 + 2u * P.nPlane]);
  }
  `}
  let em0 = ldE(ix, iy, iz0 - 1); let em1 = ldE(ix - 1, iy, iz0 - 1);
  let em2 = ldE(ix, iy - 1, iz0 - 1); let em3 = ldE(ix - 1, iy - 1, iz0 - 1);
  ${f16E ? `
  let ep0 = ldEPair(ix, iy, iz0); let ep1 = ldEPair(ix - 1, iy, iz0);
  let ep2 = ldEPair(ix, iy - 1, iz0); let ep3 = ldEPair(ix - 1, iy - 1, iz0);
  let e00 = ep0.x; let e01 = ep1.x; let e02 = ep2.x; let e03 = ep3.x;
  let e10 = ep0.y; let e11 = ep1.y; let e12 = ep2.y; let e13 = ep3.y;
  ` : `
  let e00 = ldE(ix, iy, iz0); let e01 = ldE(ix - 1, iy, iz0);
  let e02 = ldE(ix, iy - 1, iz0); let e03 = ldE(ix - 1, iy - 1, iz0);
  let e10 = ldE(ix, iy, iz0 + 1); let e11 = ldE(ix - 1, iy, iz0 + 1);
  let e12 = ldE(ix, iy - 1, iz0 + 1); let e13 = ldE(ix - 1, iy - 1, iz0 + 1);
  `}
  let m0 = nodeMask(&MASK, u32(ix), u32(iy), u32(iz0), P.nnx, P.nny);
  let z0 = P.omega * solveBlock3x3(e00, e01, e02, e03, em0, em1, em2, em3, b0, m0);
  var z1 = vec3f(0.0);
  if (has1) {
    let m1 = nodeMask(&MASK, u32(ix), u32(iy), u32(iz0 + 1), P.nnx, P.nny);
    z1 = P.omega * solveBlock3x3(e10, e11, e12, e13, e00, e01, e02, e03, b1, m1);
  }
  ${f16Y ? `
  Y[pidx] = pack2f16(z0.x, z1.x, scY);
  Y[pidx + nPlaneP] = pack2f16(z0.y, z1.y, scY);
  Y[pidx + 2u * nPlaneP] = pack2f16(z0.z, z1.z, scY);
  ` : `
  let o0 = (u32(iz0) * P.nny + u32(iy)) * P.stride + u32(ix);
  Y[o0] = z0.x; Y[o0 + P.nPlane] = z0.y; Y[o0 + 2u * P.nPlane] = z0.z;
  if (has1) {
    let o1 = o0 + P.nny * P.stride;
    Y[o1] = z1.x; Y[o1 + P.nPlane] = z1.y; Y[o1 + 2u * P.nPlane] = z1.z;
  }
  `}
  ` : `
  let iz = i32(wid.z);
  if (ix >= i32(P.nnx) || iy >= i32(P.nny) || iz >= i32(P.nnz)) { return; }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  let b = vec3f(B[idx], B[idx + P.nPlane], B[idx + 2u * P.nPlane]);
  let z = P.omega * solveBlock3x3(
    ldE(ix,     iy,     iz),
    ldE(ix - 1, iy,     iz),
    ldE(ix,     iy - 1, iz),
    ldE(ix - 1, iy - 1, iz),
    ldE(ix,     iy,     iz - 1),
    ldE(ix - 1, iy,     iz - 1),
    ldE(ix,     iy - 1, iz - 1),
    ldE(ix - 1, iy - 1, iz - 1),
    b, m);
  Y[idx] = z.x;
  Y[idx + P.nPlane] = z.y;
  Y[idx + 2u * P.nPlane] = z.z;
  `}
}`;
}

// ---------------------------------------------------------------------------
// 3. Block-Jacobi / Chebyshev Sweep (lean zero-spill version!), optionally fused with:
//      - fromZero: computes x_pre = omega0 * D^-1(E) * B on the fly
//      - doProlong: adds trilinear prolongation of XC
//      - doDotRZ: reduces (r.z, r.r, max|r|, max|z|) into PART_BIG
// ---------------------------------------------------------------------------
export function blkJacobiProlongShader(nu, {
  doProlong = false, doDotRZ = false, fromZero = false, bz = 16,
  f16X = false, f16B = false, f16Y = false, f16XC = false, f16E = false, eScale = 16384.0,
  bScaleMul = 1.0,
} = {}) {
  const usesX = !fromZero;
  const usesS = (usesX && f16X) || f16B || f16Y || (doProlong && f16XC);
  const invE = (1 / eScale).toPrecision(9);
  const anyF16Node = (usesX && f16X) || f16B || f16Y;
  const needBotBarrier = fromZero || doProlong;

  return /* wgsl */`
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32, nnyC: u32, strideC: u32, nPlaneC: u32,
  omega0: f32, nnzC: u32, p2: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
${usesX ? `@group(0) @binding(1) var<storage, read> X: array<${f16X ? 'u32' : 'f32'}>;` : ''}
@group(0) @binding(2) var<storage, read> B: array<${f16B ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> E: array<${f16E ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
@group(0) @binding(5) var<storage, read_write> Y: array<${f16Y ? 'u32' : 'f32'}>;
${doProlong ? `@group(0) @binding(6) var<storage, read> XC: array<${f16XC ? 'u32' : 'f32'}>;` : ''}
${doDotRZ ? '@group(0) @binding(7) var<storage, read_write> PART: array<vec4f>;' : ''}
${usesS ? '@group(0) @binding(8) var<storage, read> S: array<f32>;' : ''}
${F16_HELPERS}
${hadamardCode(nu)}
${fromZero ? elemELoaderCode(f16E, eScale) : ''}
${usesX ? leanNodeLoadFn('loadXRaw', 'X', f16X) : ''}
${leanNodeLoadFn('loadBRaw', 'B', f16B)}

var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
var<workgroup> sh1x: array<f32, 256>;
var<workgroup> sh1y: array<f32, 256>;
var<workgroup> sh1z: array<f32, 256>;
var<workgroup> sh2x: array<f32, 256>;
var<workgroup> sh2y: array<f32, 256>;
var<workgroup> sh2z: array<f32, 256>;
${fromZero
  ? 'var<workgroup> shE2: array<f32, 648>;'
  : 'var<workgroup> shE: array<vec2f, 256>;'}

${doProlong ? `
fn loadC(ix: u32, iy: u32, iz: u32${f16XC ? ', nPlaneCP: u32, invScC: f32' : ''}) -> vec3f {
  ${f16XC ? `
  let pidx = ((iz >> 1u) * P.nnyC + iy) * P.strideC + ix;
  let px = unpack2x16float(XC[pidx]);
  let py = unpack2x16float(XC[pidx + nPlaneCP]);
  let pz = unpack2x16float(XC[pidx + 2u * nPlaneCP]);
  let odd = (iz & 1u) != 0u;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invScC;
  ` : `
  let idx = (iz * P.nnyC + iy) * P.strideC + ix;
  return vec3f(XC[idx], XC[idx + P.nPlaneC], XC[idx + 2u * P.nPlaneC]);
  `}
}
fn prolongFromSh(nx: u32, ny: u32, ic0: u32, jc0: u32, oz: u32) -> vec3f {
  let li = (nx >> 1u) - ic0;
  let lj = (ny >> 1u) - jc0;
  let ci00 = lj * 10u + li;
  let wx1 = 0.5 * f32(nx & 1u); let wx0 = 1.0 - wx1;
  let wy1 = 0.5 * f32(ny & 1u); let wy0 = 1.0 - wy1;
  let w00 = wx0 * wy0; let w10 = wx1 * wy0; let w01 = wx0 * wy1; let w11 = wx1 * wy1;
  var pv = w00 * vec3f(sh1x[ci00], sh1y[ci00], sh1z[ci00])
         + w10 * vec3f(sh1x[ci00 + 1u], sh1y[ci00 + 1u], sh1z[ci00 + 1u])
         + w01 * vec3f(sh1x[ci00 + 10u], sh1y[ci00 + 10u], sh1z[ci00 + 10u])
         + w11 * vec3f(sh1x[ci00 + 11u], sh1y[ci00 + 11u], sh1z[ci00 + 11u]);
  if (oz != 0u) {
    let pv2 = w00 * vec3f(sh2x[ci00], sh2y[ci00], sh2z[ci00])
            + w10 * vec3f(sh2x[ci00 + 1u], sh2y[ci00 + 1u], sh2z[ci00 + 1u])
            + w01 * vec3f(sh2x[ci00 + 10u], sh2y[ci00 + 10u], sh2z[ci00 + 10u])
            + w11 * vec3f(sh2x[ci00 + 11u], sh2y[ci00 + 11u], sh2z[ci00 + 11u]);
    pv = 0.5 * (pv + pv2);
  }
  return pv;
}
` : ''}

${fromZero ? `
fn jac0FromShE(tx: u32, ty: u32, eBotOff: u32, eTopOff: u32, b: vec3f, m: vec3f) -> vec3f {
  let g00 = ty * 18u + tx;
  let g10 = g00 + 1u;
  let g01 = g00 + 18u;
  let g11 = g01 + 1u;
  return P.omega0 * solveBlock3x3(
    shE2[eTopOff + g11], shE2[eTopOff + g01], shE2[eTopOff + g10], shE2[eTopOff + g00],
    shE2[eBotOff + g11], shE2[eBotOff + g01], shE2[eBotOff + g10], shE2[eBotOff + g00],
    b, m);
}
` : `
fn loadNode(ix: i32, iy: i32, iz: i32${f16X ? ', nPlaneP: u32, invScX: f32' : ''}${doProlong ? ', ic0: u32, jc0: u32, oz: u32' : ''}) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
  var v = loadXRaw(ix, iy, iz${f16X ? ', nPlaneP, invScX' : ''});
  ${doProlong ? 'v += prolongFromSh(u32(ix), u32(iy), ic0, jc0, oz);' : ''}
  return v * m;
}
`}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 15u); let by = i32(wid.y * 15u);
  let bz0 = i32(wid.z * ${bz}u); let bz1 = min(bz0 + ${bz}, i32(P.nnz));
  let ex = bx - 1 + i32(lx); let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nex) && ey >= 0 && ey < i32(P.ney));
  let eXY = u32(max(ey, 0)) * P.nex + u32(max(ex, 0));
  let eSlice = P.nex * P.ney;

  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);
  ${doProlong ? `
  let nnxC = (P.nex >> 1u) + 1u;
  let ic0 = u32(max(bx - 1, 0)) >> 1u;
  let jc0 = u32(max(by - 1, 0)) >> 1u;
  let ciL = lidx % 10u; let cjL = lidx / 10u;
  let icL = ic0 + ciL; let jcL = jc0 + cjL;
  let validCL = (lidx < 100u && icL < nnxC && jcL < P.nnyC);
  ` : ''}
  ${fromZero ? 'let gx0 = i32(lidx % 18u); let gy0 = i32(lidx / 18u); let tE1 = lidx + 256u; let hasTE1 = tE1 < 324u; let gx1 = i32(tE1 % 18u); let gy1 = i32(tE1 / 18u);' : ''}

  ${anyF16Node ? 'let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);' : ''}
  ${doProlong && f16XC ? 'let nPlaneCP = P.strideC * P.nnyC * ((P.nnzC + 1u) >> 1u);' : ''}
  ${(usesX && f16X) ? `let invScX = 1.0 / max(S[${SL_FAST.SC_Z_CUR}u], 1e-30);` : ''}
  ${f16B ? `let invScB = 1.0 / max(S[${SL_FAST.SC_R_CUR}u] * ${bScaleMul.toPrecision(9)}, 1e-30);` : ''}
  ${f16Y ? `let scY = S[${SL_FAST.SC_Z_CUR}u];` : ''}
  ${(doProlong && f16XC) ? `let invScC = 1.0 / max(S[${SL_FAST.SC_Z_CUR}u], 1e-30);` : ''}

  ${doProlong ? `
  // Preload 10x10 coarse tile for bz0 - 1 (odd!)
  if (lidx < 100u) {
    var c0 = vec3f(0.0); var c1 = vec3f(0.0);
    if (bz0 - 1 >= 0 && validCL) {
      let K0 = u32(bz0 - 1) >> 1u;
      if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0${f16XC ? ', nPlaneCP, invScC' : ''}); }
      if (K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u${f16XC ? ', nPlaneCP, invScC' : ''}); }
    }
    sh1x[lidx] = c0.x; sh1y[lidx] = c0.y; sh1z[lidx] = c0.z;
    sh2x[lidx] = c1.x; sh2y[lidx] = c1.y; sh2z[lidx] = c1.z;
  }
  ` : ''}
  ${fromZero ? `
  {
    ${f16E ? `
    let ep0 = ldEPair(bx - 2 + gx0, by - 2 + gy0, bz0 - 2);
    shE2[lidx] = ep0.x; shE2[324u + lidx] = ep0.y;
    if (hasTE1) {
      let ep1 = ldEPair(bx - 2 + gx1, by - 2 + gy1, bz0 - 2);
      shE2[tE1] = ep1.x; shE2[324u + tE1] = ep1.y;
    }
    ` : `
    shE2[lidx] = ldE(bx - 2 + gx0, by - 2 + gy0, bz0 - 2);
    shE2[324u + lidx] = ldE(bx - 2 + gx0, by - 2 + gy0, bz0 - 1);
    if (hasTE1) {
      shE2[tE1] = ldE(bx - 2 + gx1, by - 2 + gy1, bz0 - 2);
      shE2[324u + tE1] = ldE(bx - 2 + gx1, by - 2 + gy1, bz0 - 1);
    }
    `}
  }
  ` : ''}
  ${(doProlong || fromZero) ? 'workgroupBarrier();' : ''}
  ${fromZero ? 'var eSlotCur = 1u;' : ''}

  ${fromZero ? `
  {
    let nx0 = bx - 1 + tx0; let ny0 = by - 1 + ty0; let z0 = bz0 - 1;
    var v0 = vec3f(0.0);
    if (z0 >= 0 && z0 < i32(P.nnz) && nx0 >= 0 && nx0 < i32(P.nnx) && ny0 >= 0 && ny0 < i32(P.nny)) {
      let m = nodeMask(&MASK, u32(nx0), u32(ny0), u32(z0), P.nnx, P.nny);
      let bval = loadBRaw(nx0, ny0, z0${f16B ? ', nPlaneP, invScB' : ''}) * m;
      v0 = jac0FromShE(u32(tx0), u32(ty0), 0u, 324u, bval, m);
      ${doProlong ? 'v0 = (v0 + prolongFromSh(u32(nx0), u32(ny0), ic0, jc0, 1u)) * m;' : ''}
    }
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
      let nx1 = bx - 1 + tx1; let ny1 = by - 1 + ty1;
      var v1 = vec3f(0.0);
      if (z0 >= 0 && z0 < i32(P.nnz) && nx1 >= 0 && nx1 < i32(P.nnx) && ny1 >= 0 && ny1 < i32(P.nny)) {
        let m = nodeMask(&MASK, u32(nx1), u32(ny1), u32(z0), P.nnx, P.nny);
        let bval = loadBRaw(nx1, ny1, z0${f16B ? ', nPlaneP, invScB' : ''}) * m;
        v1 = jac0FromShE(u32(tx1), u32(ty1), 0u, 324u, bval, m);
        ${doProlong ? 'v1 = (v1 + prolongFromSh(u32(nx1), u32(ny1), ic0, jc0, 1u)) * m;' : ''}
      }
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }
  ` : `
  {
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1${f16X ? ', nPlaneP, invScX' : ''}${doProlong ? ', ic0, jc0, 1u' : ''});
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1${f16X ? ', nPlaneP, invScX' : ''}${doProlong ? ', ic0, jc0, 1u' : ''});
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }
  `}
  workgroupBarrier();

  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
  var prevE = 0.0;
  var curSlot = 0u;
  ${f16Y ? 'var yEven = vec3f(0.0);' : ''}
  ${doDotRZ ? 'var accRZ = 0.0; var accRR = 0.0; var maxR = 0.0; var maxZ = 0.0;' : ''}

  for (var ez = bz0 - 1; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let zLoad = ez + 1;
    ${doProlong ? `
    let ozL = u32(zLoad) & 1u;
    if (lidx < 100u) {
      var c0 = vec3f(0.0); var c1 = vec3f(0.0);
      if (zLoad >= 0 && zLoad < i32(P.nnz) && validCL) {
        let K0 = u32(zLoad) >> 1u;
        if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0${f16XC ? ', nPlaneCP, invScC' : ''}); }
        if (ozL != 0u && K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u${f16XC ? ', nPlaneCP, invScC' : ''}); }
      }
      sh1x[lidx] = c0.x; sh1y[lidx] = c0.y; sh1z[lidx] = c0.z;
      if (ozL != 0u) { sh2x[lidx] = c1.x; sh2y[lidx] = c1.y; sh2z[lidx] = c1.z; }
    }
    ` : ''}
    ${fromZero ? `
    let eSlotNxt = 1u - eSlotCur;
    let eCurOff = eSlotCur * 324u;
    let eNxtOff = eSlotNxt * 324u;
    shE2[eNxtOff + lidx] = ldE(bx - 2 + gx0, by - 2 + gy0, zLoad);
    if (hasTE1) { shE2[eNxtOff + tE1] = ldE(bx - 2 + gx1, by - 2 + gy1, zLoad); }
    ` : ''}
    ${(doProlong || fromZero) ? 'workgroupBarrier();' : ''}

    ${fromZero ? `
    {
      let nx0 = bx - 1 + tx0; let ny0 = by - 1 + ty0;
      var v0 = vec3f(0.0);
      if (zLoad >= 0 && zLoad < i32(P.nnz) && nx0 >= 0 && nx0 < i32(P.nnx) && ny0 >= 0 && ny0 < i32(P.nny)) {
        let m = nodeMask(&MASK, u32(nx0), u32(ny0), u32(zLoad), P.nnx, P.nny);
        let bval = loadBRaw(nx0, ny0, zLoad${f16B ? ', nPlaneP, invScB' : ''}) * m;
        v0 = jac0FromShE(u32(tx0), u32(ty0), eCurOff, eNxtOff, bval, m);
        ${doProlong ? 'v0 = (v0 + prolongFromSh(u32(nx0), u32(ny0), ic0, jc0, ozL)) * m;' : ''}
      }
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
        let nx1 = bx - 1 + tx1; let ny1 = by - 1 + ty1;
        var v1 = vec3f(0.0);
        if (zLoad >= 0 && zLoad < i32(P.nnz) && nx1 >= 0 && nx1 < i32(P.nnx) && ny1 >= 0 && ny1 < i32(P.nny)) {
          let m = nodeMask(&MASK, u32(nx1), u32(ny1), u32(zLoad), P.nnx, P.nny);
          let bval = loadBRaw(nx1, ny1, zLoad${f16B ? ', nPlaneP, invScB' : ''}) * m;
          v1 = jac0FromShE(u32(tx1), u32(ty1), eCurOff, eNxtOff, bval, m);
          ${doProlong ? 'v1 = (v1 + prolongFromSh(u32(nx1), u32(ny1), ic0, jc0, ozL)) * m;' : ''}
        }
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }
    ` : `
    {
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad${f16X ? ', nPlaneP, invScX' : ''}${doProlong ? ', ic0, jc0, ozL' : ''});
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad${f16X ? ', nPlaneP, invScX' : ''}${doProlong ? ', ic0, jc0, ozL' : ''});
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }
    `}
    workgroupBarrier();

    var f0 = vec3f(0.0); var f1 = vec3f(0.0); var f2 = vec3f(0.0); var f3 = vec3f(0.0);
    var nf4 = vec3f(0.0); var nf5 = vec3f(0.0); var nf6 = vec3f(0.0); var nf7 = vec3f(0.0);
    var curE = 0.0;
    ${!needBotBarrier ? 'let siSelf = curOff + ly * 17u + lx; let u_self = vec3f(suX[siSelf], suY[siSelf], suZ[siSelf]);' : ''}
    if (validXY && ez >= 0 && ez < i32(P.nez)) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      ${fromZero
        ? 'curE = shE2[eCurOff + (ly + 1u) * 18u + (lx + 1u)];'
        : f16E ? `
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      curE = select(ep.x, ep.y, (ez & 1) != 0) * ${invE};`
          : 'curE = E[u32(ez) * eSlice + eXY];'}
      let F = hadamardApply(
        ${!needBotBarrier ? 'u_self' : 'vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00])'},
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]), curE);
      f0 = F.f0; f1 = F.f1; f2 = F.f2; f3 = F.f3;
      nf4 = F.f4; nf5 = F.f5; nf6 = F.f6; nf7 = F.f7;
    }

    if (ez >= bz0) {
      let p0 = f0 + pf4; let p1 = f1 + pf5; let p2 = f2 + pf6; let p3 = f3 + pf7;
      sh1x[lidx] = p1.x; sh1y[lidx] = p1.y; sh1z[lidx] = p1.z;
      sh2x[lidx] = p3.x; sh2y[lidx] = p3.y; sh2z[lidx] = p3.z;
      ${!fromZero ? 'shE[lidx] = vec2f(curE, prevE);' : ''}
      workgroupBarrier();

      var rowBot = p0; var rowTop = p2;
      ${!fromZero ? 'var e15 = vec2f(0.0);' : ''}
      if (lx >= 1u) {
        let lm = lidx - 1u;
        rowBot += vec3f(sh1x[lm], sh1y[lm], sh1z[lm]);
        rowTop += vec3f(sh2x[lm], sh2y[lm], sh2z[lm]);
        ${!fromZero ? 'e15 = shE[lm];' : ''}
      }
      workgroupBarrier();

      sh1x[lidx] = rowTop.x; sh1y[lidx] = rowTop.y; sh1z[lidx] = rowTop.z;
      ${fromZero
        ? 'sh2x[lidx] = prevE;'
        : 'shE[lidx] = vec2f(curE, e15.x); sh2x[lidx] = prevE; sh2y[lidx] = e15.y;'}
      workgroupBarrier();

      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u); let oy = by + i32(ly - 1u);
        if (ox < i32(P.nnx) && oy < i32(P.nny)) {
          let ym = lidx - 16u;
          let a = rowBot + vec3f(sh1x[ym], sh1y[ym], sh1z[ym]);
          ${fromZero ? `
          let g00 = ly * 18u + lx;
          let e0 = shE2[eCurOff + g00 + 19u];
          let e1 = shE2[eCurOff + g00 + 18u];
          let e2 = shE2[eCurOff + g00 + 1u];
          let e3 = shE2[eCurOff + g00];
          let e4 = prevE;
          let e5 = sh2x[lidx - 1u];
          let e6 = sh2x[ym];
          let e7 = sh2x[ym - 1u];
          ` : `
          let e23 = shE[ym];
          let e0 = curE; let e1 = e15.x; let e2 = e23.x; let e3 = e23.y;
          let e4 = prevE; let e5 = e15.y; let e6 = sh2x[ym]; let e7 = sh2y[ym];
          `}
          ${needBotBarrier ? 'let si = curOff + ly * 17u + lx; let u_self = vec3f(suX[si], suY[si], suZ[si]);' : ''}
          let m = nodeMask(&MASK, u32(ox), u32(oy), u32(ez), P.nnx, P.nny);
          let b_val = loadBRaw(ox, oy, ez${f16B ? ', nPlaneP, invScB' : ''}) * m;
          let delta = P.omega * solveBlock3x3(e0, e1, e2, e3, e4, e5, e6, e7, b_val - a, m);
          let u_new = (u_self + delta) * m;
          ${f16Y ? `
          if ((ez & 1) == 0) {
            yEven = u_new;
            if (ez + 1 == i32(P.nnz)) {
              let pidx = ((u32(ez) >> 1u) * P.nny + u32(oy)) * P.stride + u32(ox);
              Y[pidx] = pack2f16(u_new.x, 0.0, scY);
              Y[pidx + nPlaneP] = pack2f16(u_new.y, 0.0, scY);
              Y[pidx + 2u * nPlaneP] = pack2f16(u_new.z, 0.0, scY);
            }
          } else {
            let pidx = ((u32(ez) >> 1u) * P.nny + u32(oy)) * P.stride + u32(ox);
            Y[pidx] = pack2f16(yEven.x, u_new.x, scY);
            Y[pidx + nPlaneP] = pack2f16(yEven.y, u_new.y, scY);
            Y[pidx + 2u * nPlaneP] = pack2f16(yEven.z, u_new.z, scY);
          }
          ` : `
          let idx = (u32(ez) * P.nny + u32(oy)) * P.stride + u32(ox);
          Y[idx] = u_new.x;
          Y[idx + P.nPlane] = u_new.y;
          Y[idx + 2u * P.nPlane] = u_new.z;
          `}
          ${doDotRZ ? `
          accRZ += dot(b_val, u_new);
          accRR += dot(b_val, b_val);
          let ar = abs(b_val);
          maxR = max(maxR, max(ar.x, max(ar.y, ar.z)));
          let az = abs(u_new);
          maxZ = max(maxZ, max(az.x, max(az.y, az.z)));
          ` : ''}
        }
      }
    }${needBotBarrier ? '\n    workgroupBarrier();' : ' else {\n      workgroupBarrier();\n    }'}
    pf4 = nf4; pf5 = nf5; pf6 = nf6; pf7 = nf7;
    prevE = curE;
    curSlot = nxtSlot;
    ${fromZero ? 'eSlotCur = eSlotNxt;' : ''}
  }

  ${doDotRZ ? `
  ${!needBotBarrier ? 'workgroupBarrier();' : ''}
  sh1x[lidx] = accRZ;
  sh1y[lidx] = accRR;
  sh2x[lidx] = maxR;
  sh2y[lidx] = maxZ;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) {
      sh1x[lidx] += sh1x[lidx + s];
      sh1y[lidx] += sh1y[lidx + s];
      sh2x[lidx] = max(sh2x[lidx], sh2x[lidx + s]);
      sh2y[lidx] = max(sh2y[lidx], sh2y[lidx + s]);
    }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(sh1x[0], sh1y[0], sh2x[0], sh2y[0]);
  }
  ` : ''}
}`;
}

// ---------------------------------------------------------------------------
// 4. Fused Residual + Trilinear Full-Weighting Restriction (lean zero-spill!)
// ---------------------------------------------------------------------------
export function residRestrictShader(nu, {
  fromZero = false, bzC = 8,
  f16X = false, f16B = false, f16BC = false, f16E = false, eScale = 16384.0,
  bScaleMul = 1.0,
} = {}) {
  const usesX = !fromZero;
  const usesS = (usesX && f16X) || f16B || f16BC;
  const invE = (1 / eScale).toPrecision(9);
  const bcScaleMul = bScaleMul * 0.5;
  return /* wgsl */`
struct RestrictU {
  nexF: u32, neyF: u32, nezF: u32, nnxF: u32,
  nnyF: u32, nnzF: u32, strideF: u32, nPlaneF: u32,
  nnxC: u32, nnyC: u32, nnzC: u32, strideC: u32,
  nPlaneC: u32, omega0: f32, p1: u32, p2: u32,
};
@group(0) @binding(0) var<uniform> P: RestrictU;
${usesX ? `@group(0) @binding(1) var<storage, read> X: array<${f16X ? 'u32' : 'f32'}>;` : ''}
@group(0) @binding(2) var<storage, read> B: array<${f16B ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> E: array<${f16E ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> MASKF: array<u32>;
@group(0) @binding(5) var<storage, read> MASKC: array<u32>;
@group(0) @binding(6) var<storage, read_write> BC: array<${f16BC ? 'u32' : 'f32'}>;
${usesS ? '@group(0) @binding(7) var<storage, read> S: array<f32>;' : ''}
${F16_HELPERS}
${hadamardCode(nu)}
${fromZero ? elemELoaderCode(f16E, eScale, 'P.nexF', 'P.neyF', 'P.nezF') : ''}
${usesX ? leanNodeLoadFn('loadXRaw', 'X', f16X, 'P.nnxF', 'P.nnyF', 'P.nnzF', 'P.strideF', 'P.nPlaneF') : ''}
${leanNodeLoadFn('loadBRaw', 'B', f16B, 'P.nnxF', 'P.nnyF', 'P.nnzF', 'P.strideF', 'P.nPlaneF')}

var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
var<workgroup> sh1x: array<f32, 256>;
var<workgroup> sh1y: array<f32, 256>;
var<workgroup> sh1z: array<f32, 256>;
var<workgroup> sh2x: array<f32, 256>;
var<workgroup> sh2y: array<f32, 256>;
var<workgroup> sh2z: array<f32, 256>;
${fromZero
  ? 'var<workgroup> shE2: array<f32, 648>;'
  : 'var<workgroup> sh3x: array<f32, 256>;\nvar<workgroup> sh3y: array<f32, 256>;\nvar<workgroup> sh3z: array<f32, 256>;'}

${fromZero ? `
fn jac0FromShE(tx: u32, ty: u32, eBotOff: u32, eTopOff: u32, b: vec3f, m: vec3f) -> vec3f {
  let g00 = ty * 18u + tx;
  let g10 = g00 + 1u;
  let g01 = g00 + 18u;
  let g11 = g01 + 1u;
  return P.omega0 * solveBlock3x3(
    shE2[eTopOff + g11], shE2[eTopOff + g01], shE2[eTopOff + g10], shE2[eTopOff + g00],
    shE2[eBotOff + g11], shE2[eBotOff + g01], shE2[eBotOff + g10], shE2[eBotOff + g00],
    b, m);
}
` : `
fn loadNode(ix: i32, iy: i32, iz: i32${f16X ? ', nPlaneFP: u32, invScX: f32' : ''}) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnxF) || iy < 0 || iy >= i32(P.nnyF) || iz < 0 || iz >= i32(P.nnzF)) { return vec3f(0.0); }
  let m = nodeMask(&MASKF, u32(ix), u32(iy), u32(iz), P.nnxF, P.nnyF);
  return loadXRaw(ix, iy, iz${f16X ? ', nPlaneFP, invScX' : ''}) * m;
}
`}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let cx0 = i32(wid.x * 7u);
  let cy0 = i32(wid.y * 7u);
  let cz0 = i32(wid.z * ${bzC}u);
  let cz1 = min(cz0 + ${bzC}, i32(P.nnzC));
  let bx = 2 * cx0 - 1;
  let by = 2 * cy0 - 1;
  let ex = bx - 1 + i32(lx);
  let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nexF) && ey >= 0 && ey < i32(P.neyF));
  let eXY = u32(max(ey, 0)) * P.nexF + u32(max(ex, 0));
  let eSlice = P.nexF * P.neyF;

  let zStart = 2 * cz0 - 2;
  let zEnd = 2 * cz1 - 1;

  ${(usesX && f16X) || f16B ? 'let nPlaneFP = P.strideF * P.nnyF * ((P.nnzF + 1u) >> 1u);' : ''}
  ${f16BC ? 'let nPlaneCP = P.strideC * P.nnyC * ((P.nnzC + 1u) >> 1u);' : ''}
  ${(usesX && f16X) ? `let invScX = 1.0 / max(S[${SL_FAST.SC_Z_CUR}u], 1e-30);` : ''}
  ${f16B ? `let invScB = 1.0 / max(S[${SL_FAST.SC_R_CUR}u] * ${bScaleMul.toPrecision(9)}, 1e-30);` : ''}
  ${f16BC ? `let scBC = S[${SL_FAST.SC_R_CUR}u] * ${bcScaleMul.toPrecision(9)};` : ''}

  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);
  ${fromZero ? 'let gx0 = i32(lidx % 18u); let gy0 = i32(lidx / 18u); let tE1 = lidx + 256u; let hasTE1 = tE1 < 324u; let gx1 = i32(tE1 % 18u); let gy1 = i32(tE1 / 18u);' : ''}

  ${fromZero ? `
  {
    shE2[lidx] = ldE(bx - 2 + gx0, by - 2 + gy0, zStart - 1);
    shE2[324u + lidx] = ldE(bx - 2 + gx0, by - 2 + gy0, zStart);
    if (hasTE1) {
      shE2[tE1] = ldE(bx - 2 + gx1, by - 2 + gy1, zStart - 1);
      shE2[324u + tE1] = ldE(bx - 2 + gx1, by - 2 + gy1, zStart);
    }
  }
  workgroupBarrier();
  var eSlotCur = 1u;
  for (var t = lidx; t < 289u; t += 256u) {
    let tx = i32(t % 17u); let ty = i32(t / 17u);
    let nx = bx - 1 + tx; let ny = by - 1 + ty;
    var v = vec3f(0.0);
    if (zStart >= 0 && zStart < i32(P.nnzF) && nx >= 0 && nx < i32(P.nnxF) && ny >= 0 && ny < i32(P.nnyF)) {
      let m = nodeMask(&MASKF, u32(nx), u32(ny), u32(zStart), P.nnxF, P.nnyF);
      let bval = loadBRaw(nx, ny, zStart${f16B ? ', nPlaneFP, invScB' : ''}) * m;
      v = jac0FromShE(u32(tx), u32(ty), 0u, 324u, bval, m);
    }
    suX[t] = v.x; suY[t] = v.y; suZ[t] = v.z;
  }
  ` : `
  {
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zStart${f16X ? ', nPlaneFP, invScX' : ''});
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zStart${f16X ? ', nPlaneFP, invScX' : ''});
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }
  `}
  workgroupBarrier();

  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
  var curSlot = 0u;
  var accCur = vec3f(0.0);
  ${f16BC ? 'var bcEven = vec3f(0.0);' : ''}
  let ci = lidx % 7u;
  let cj = lidx / 7u;

  for (var ez = zStart; ez <= zEnd; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let zLoad = ez + 1;

    ${fromZero ? `
    let eSlotNxt = 1u - eSlotCur;
    let eCurOff = eSlotCur * 324u;
    let eNxtOff = eSlotNxt * 324u;
    shE2[eNxtOff + lidx] = ldE(bx - 2 + gx0, by - 2 + gy0, zLoad);
    if (hasTE1) { shE2[eNxtOff + tE1] = ldE(bx - 2 + gx1, by - 2 + gy1, zLoad); }
    workgroupBarrier();
    for (var t = lidx; t < 289u; t += 256u) {
      let tx = i32(t % 17u); let ty = i32(t / 17u);
      let nx = bx - 1 + tx; let ny = by - 1 + ty;
      var v = vec3f(0.0);
      if (zLoad >= 0 && zLoad < i32(P.nnzF) && nx >= 0 && nx < i32(P.nnxF) && ny >= 0 && ny < i32(P.nnyF)) {
        let m = nodeMask(&MASKF, u32(nx), u32(ny), u32(zLoad), P.nnxF, P.nnyF);
        let bval = loadBRaw(nx, ny, zLoad${f16B ? ', nPlaneFP, invScB' : ''}) * m;
        v = jac0FromShE(u32(tx), u32(ty), eCurOff, eNxtOff, bval, m);
      }
      suX[nxtOff + t] = v.x; suY[nxtOff + t] = v.y; suZ[nxtOff + t] = v.z;
    }
    ` : `
    {
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad${f16X ? ', nPlaneFP, invScX' : ''});
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad${f16X ? ', nPlaneFP, invScX' : ''});
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }
    `}
    workgroupBarrier();

    var f0 = vec3f(0.0); var f1 = vec3f(0.0); var f2 = vec3f(0.0); var f3 = vec3f(0.0);
    var nf4 = vec3f(0.0); var nf5 = vec3f(0.0); var nf6 = vec3f(0.0); var nf7 = vec3f(0.0);
    if (validXY && ez >= 0 && ez < i32(P.nezF)) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      ${fromZero
        ? 'let Ee = shE2[eCurOff + (ly + 1u) * 18u + (lx + 1u)];'
        : f16E ? `
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      let Ee = select(ep.x, ep.y, (ez & 1) != 0) * ${invE};`
          : 'let Ee = E[u32(ez) * eSlice + eXY];'}
      let F = hadamardApply(
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]), Ee);
      f0 = F.f0; f1 = F.f1; f2 = F.f2; f3 = F.f3;
      nf4 = F.f4; nf5 = F.f5; nf6 = F.f6; nf7 = F.f7;
    }

    if (ez >= 2 * cz0 - 1) {
      let p0 = f0 + pf4; let p1 = f1 + pf5; let p2 = f2 + pf6; let p3 = f3 + pf7;
      sh1x[lidx] = p1.x; sh1y[lidx] = p1.y; sh1z[lidx] = p1.z;
      sh2x[lidx] = p3.x; sh2y[lidx] = p3.y; sh2z[lidx] = p3.z;
      workgroupBarrier();
      var rowBot = p0; var rowTop = p2;
      if (lx >= 1u) {
        let lm = lidx - 1u;
        rowBot += vec3f(sh1x[lm], sh1y[lm], sh1z[lm]);
        rowTop += vec3f(sh2x[lm], sh2y[lm], sh2z[lm]);
      }
      ${fromZero ? `
      workgroupBarrier();
      sh1x[lidx] = rowTop.x; sh1y[lidx] = rowTop.y; sh1z[lidx] = rowTop.z;
      workgroupBarrier();
      ` : `
      sh3x[lidx] = rowTop.x; sh3y[lidx] = rowTop.y; sh3z[lidx] = rowTop.z;
      workgroupBarrier();
      `}

      var rf = vec3f(0.0);
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u);
        let oy = by + i32(ly - 1u);
        if (ox >= 0 && ox < i32(P.nnxF) && oy >= 0 && oy < i32(P.nnyF) && ez >= 0 && ez < i32(P.nnzF)) {
          let ym = lidx - 16u;
          let a = rowBot + vec3f(${fromZero ? 'sh1x[ym], sh1y[ym], sh1z[ym]' : 'sh3x[ym], sh3y[ym], sh3z[ym]'});
          let m = nodeMask(&MASKF, u32(ox), u32(oy), u32(ez), P.nnxF, P.nnyF);
          rf = (loadBRaw(ox, oy, ez${f16B ? ', nPlaneFP, invScB' : ''}) - a) * m;
        }
      }
      // Write rf into sh2 (free since Barrier 3!) -> eliminates Barrier 5!
      sh2x[lidx] = rf.x; sh2y[lidx] = rf.y; sh2z[lidx] = rf.z;
      workgroupBarrier();

      if (lidx < 49u) {
        let lxc = 2u * ci + 2u;
        let lyc = 2u * cj + 2u;
        let cidx = lyc * 16u + lxc;
        let sC = vec3f(sh2x[cidx], sh2y[cidx], sh2z[cidx]);
        let sE = vec3f(sh2x[cidx - 1u] + sh2x[cidx + 1u] + sh2x[cidx - 16u] + sh2x[cidx + 16u],
                       sh2y[cidx - 1u] + sh2y[cidx + 1u] + sh2y[cidx - 16u] + sh2y[cidx + 16u],
                       sh2z[cidx - 1u] + sh2z[cidx + 1u] + sh2z[cidx - 16u] + sh2z[cidx + 16u]);
        let sK = vec3f(sh2x[cidx - 17u] + sh2x[cidx - 15u] + sh2x[cidx + 15u] + sh2x[cidx + 17u],
                       sh2y[cidx - 17u] + sh2y[cidx - 15u] + sh2y[cidx + 15u] + sh2y[cidx + 17u],
                       sh2z[cidx - 17u] + sh2z[cidx - 15u] + sh2z[cidx + 15u] + sh2z[cidx + 17u]);
        let xySum = sC + 0.5 * sE + 0.25 * sK;
        let relZ = u32(ez - (2 * cz0 - 1));
        if ((relZ & 1u) == 0u) {
          let half = 0.5 * xySum;
          if (relZ > 0u) {
            let ck = u32(cz0) + (relZ >> 1u) - 1u;
            let cx = u32(cx0) + ci;
            let cy = u32(cy0) + cj;
            if (cx < P.nnxC && cy < P.nnyC && ck < P.nnzC) {
              let mc = nodeMask(&MASKC, cx, cy, ck, P.nnxC, P.nnyC);
              let val = (accCur + half) * mc;
              ${f16BC ? `
              if ((ck & 1u) == 0u) {
                bcEven = val;
                if (ck + 1u == P.nnzC) {
                  let pidxC = ((ck >> 1u) * P.nnyC + cy) * P.strideC + cx;
                  BC[pidxC] = pack2f16(val.x, 0.0, scBC);
                  BC[pidxC + nPlaneCP] = pack2f16(val.y, 0.0, scBC);
                  BC[pidxC + 2u * nPlaneCP] = pack2f16(val.z, 0.0, scBC);
                }
              } else {
                let pidxC = ((ck >> 1u) * P.nnyC + cy) * P.strideC + cx;
                BC[pidxC] = pack2f16(bcEven.x, val.x, scBC);
                BC[pidxC + nPlaneCP] = pack2f16(bcEven.y, val.y, scBC);
                BC[pidxC + 2u * nPlaneCP] = pack2f16(bcEven.z, val.z, scBC);
              }
              ` : `
              let outC = (ck * P.nnyC + cy) * P.strideC + cx;
              BC[outC] = val.x;
              BC[outC + P.nPlaneC] = val.y;
              BC[outC + 2u * P.nPlaneC] = val.z;
              `}
            }
          }
          accCur = half;
        } else {
          accCur += xySum;
        }
      }
    } else {
      workgroupBarrier();
    }
    pf4 = nf4; pf5 = nf5; pf6 = nf6; pf7 = nf7;
    curSlot = nxtSlot;
    ${fromZero ? 'eSlotCur = eSlotNxt;' : ''}
  }
}`;
}

// ---------------------------------------------------------------------------
// 5. Element-centric z^T K z energy dot product (lean zero-spill!)
// ---------------------------------------------------------------------------
export function energyDotShader(nu, { bz = 16, f16Z = false, f16E = false, eScale = 16384.0, scZSlot = SL_FAST.SC_Z_CUR } = {}) {
  const invE = (1 / eScale).toPrecision(9);
  return /* wgsl */`
struct GridU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: GridU;
@group(0) @binding(1) var<storage, read> Z: array<${f16Z ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read> E: array<${f16E ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;
@group(0) @binding(4) var<storage, read_write> PART: array<vec4f>;
${f16Z ? '@group(0) @binding(5) var<storage, read> S: array<f32>;' : ''}
${hadamardCode(nu)}
${leanNodeLoadFn('loadZRaw', 'Z', f16Z)}

var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;

fn loadNode(ix: i32, iy: i32, iz: i32${f16Z ? ', nPlaneP: u32, invSc: f32' : ''}) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
  return loadZRaw(ix, iy, iz${f16Z ? ', nPlaneP, invSc' : ''}) * m;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${bz}u); let bz1 = min(bz0 + ${bz}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let eXY = u32(ey) * P.nex + u32(ex);
  let eSlice = P.nex * P.ney;
  ${f16Z ? `let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u); let invSc = 1.0 / max(S[${scZSlot}u], 1e-30);` : ''}

  for (var t = lidx; t < 289u; t += 256u) {
    let tx = i32(t % 17u); let ty = i32(t / 17u);
    let v = loadNode(bx + tx, by + ty, bz0${f16Z ? ', nPlaneP, invSc' : ''});
    suX[t] = v.x; suY[t] = v.y; suZ[t] = v.z;
  }
  workgroupBarrier();

  var acc = 0.0;
  var curSlot = 0u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    for (var t = lidx; t < 289u; t += 256u) {
      let tx = i32(t % 17u); let ty = i32(t / 17u);
      let v = loadNode(bx + tx, by + ty, ez + 1${f16Z ? ', nPlaneP, invSc' : ''});
      suX[nxtOff + t] = v.x; suY[nxtOff + t] = v.y; suZ[nxtOff + t] = v.z;
    }
    workgroupBarrier();
    if (validXY) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      let se = hadamardEnergy(
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]));
      ${f16E ? `
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      acc += select(ep.x, ep.y, (ez & 1) != 0) * ${invE} * se;
      ` : 'acc += E[u32(ez) * eSlice + eXY] * se;'}
    }
    workgroupBarrier();
    curSlot = nxtSlot;
  }

  suX[lidx] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) { suX[lidx] += suX[lidx + s]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(suX[0], 0.0, 0.0, 0.0);
  }
}`;
}

// ---------------------------------------------------------------------------
// 5b. Fused Ping-Pong CG Direction Update + p.r + p^T K p Energy Dot (lean!)
//     POUT = Z + beta * PIN ; computes (p^T K p, p.r) in ONE 2.5D sliding-Z pass!
//     When beta == 0: SKIPS reading PIN AND R completely!
//     Note: when f16P, POUT writes pair (su[curOff + t], pv) on odd zLoad -> ZERO extra registers!
// ---------------------------------------------------------------------------
export function cgEnergyDotShader(nu, {
  bz = 16, f16Z = false, f16P = false, f16R = false, f16E = false, eScale = 16384.0,
} = {}) {
  const anyF16Node = f16Z || f16P || f16R;
  const invE = (1 / eScale).toPrecision(9);
  return /* wgsl */`
struct CgEnergyU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: CgEnergyU;
@group(0) @binding(1) var<storage, read> Z: array<${f16Z ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read> PIN: array<${f16P ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> R: array<${f16R ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> E: array<${f16E ? 'u32' : 'f32'}>;
@group(0) @binding(5) var<storage, read> MASK: array<u32>;
@group(0) @binding(6) var<storage, read> S: array<f32>;
@group(0) @binding(7) var<storage, read_write> POUT: array<${f16P ? 'u32' : 'f32'}>;
@group(0) @binding(8) var<storage, read_write> PART: array<vec4f>;
${F16_HELPERS}
${hadamardCode(nu)}
${leanNodeLoadFn('loadZRaw', 'Z', f16Z)}
${leanNodeLoadFn('loadPinRaw', 'PIN', f16P)}
${leanNodeLoadFn('loadRRaw', 'R', f16R)}

var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${bz}u); let bz1 = min(bz0 + ${bz}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let eXY = u32(ey) * P.nex + u32(ex);
  let eSlice = P.nex * P.ney;

  let prevOpen = S[P.sPrevOpen];
  let rzPrev = S[P.sPrevRZ];
  let rzCur = S[P.sCurRZ];
  var beta = 0.0;
  if (prevOpen < 0.5 && rzPrev > 0.0 && rzCur > 0.0) {
    let b = rzCur / rzPrev;
    if (b > 0.0 && b < 4.0) { beta = b; }
  }
  let hasBeta = (beta != 0.0);

  ${anyF16Node ? 'let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);' : ''}
  ${f16Z ? `let invScZ = 1.0 / max(S[${SL_FAST.SC_Z_CUR}u], 1e-30);` : ''}
  ${f16P ? `let invScPin = 1.0 / max(S[${SL_FAST.SC_P_IN}u], 1e-30); let scPout = S[${SL_FAST.SC_Z_CUR}u];` : ''}
  ${f16R ? `let invScR = 1.0 / max(S[${SL_FAST.SC_R_CUR}u], 1e-30);` : ''}

  var accPKP = 0.0;
  var accPR = 0.0;

  // Preload bz0 (EVEN! Always ownZ = true)
  for (var t = lidx; t < 289u; t += 256u) {
    let tx = i32(t % 17u); let ty = i32(t / 17u);
    let nx = bx + tx; let ny = by + ty;
    var pv = vec3f(0.0);
    if (nx < i32(P.nnx) && ny < i32(P.nny) && bz0 < i32(P.nnz)) {
      let ux = u32(nx); let uy = u32(ny); let uz = u32(bz0);
      let m = nodeMask(&MASK, ux, uy, uz, P.nnx, P.nny);
      pv = loadZRaw(nx, ny, bz0${f16Z ? ', nPlaneP, invScZ' : ''});
      if (hasBeta) { pv += beta * loadPinRaw(nx, ny, bz0${f16P ? ', nPlaneP, invScPin' : ''}); }
      pv *= m;
      let own = (tx < 16 || nx == i32(P.nex)) && (ty < 16 || ny == i32(P.ney));
      if (own) {
        if (hasBeta) { accPR += dot(pv, loadRRaw(nx, ny, bz0${f16R ? ', nPlaneP, invScR' : ''})); }
        ${!f16P ? `
        let idxO = (uz * P.nny + uy) * P.stride + ux;
        POUT[idxO] = pv.x; POUT[idxO + P.nPlane] = pv.y; POUT[idxO + 2u * P.nPlane] = pv.z;
        ` : ''}
      }
    }
    suX[t] = pv.x; suY[t] = pv.y; suZ[t] = pv.z;
  }
  workgroupBarrier();

  var curSlot = 0u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let zLoad = ez + 1;
    let ownZ = (zLoad < bz1) || (zLoad == i32(P.nez));

    for (var t = lidx; t < 289u; t += 256u) {
      let tx = i32(t % 17u); let ty = i32(t / 17u);
      let nx = bx + tx; let ny = by + ty;
      var pv = vec3f(0.0);
      if (nx < i32(P.nnx) && ny < i32(P.nny) && zLoad < i32(P.nnz)) {
        let ux = u32(nx); let uy = u32(ny); let uz = u32(zLoad);
        let m = nodeMask(&MASK, ux, uy, uz, P.nnx, P.nny);
        pv = loadZRaw(nx, ny, zLoad${f16Z ? ', nPlaneP, invScZ' : ''});
        if (hasBeta) { pv += beta * loadPinRaw(nx, ny, zLoad${f16P ? ', nPlaneP, invScPin' : ''}); }
        pv *= m;
        let own = ownZ && (tx < 16 || nx == i32(P.nex)) && (ty < 16 || ny == i32(P.ney));
        if (own) {
          if (hasBeta) { accPR += dot(pv, loadRRaw(nx, ny, zLoad${f16R ? ', nPlaneP, invScR' : ''})); }
          ${f16P ? `
          // Even slice (zLoad - 1) is ALREADY sitting in su[curOff + t] -> zero extra registers!
          if ((zLoad & 1) == 1) {
            let pidx = ((uz >> 1u) * P.nny + uy) * P.stride + ux;
            POUT[pidx] = pack2f16(suX[curOff + t], pv.x, scPout);
            POUT[pidx + nPlaneP] = pack2f16(suY[curOff + t], pv.y, scPout);
            POUT[pidx + 2u * nPlaneP] = pack2f16(suZ[curOff + t], pv.z, scPout);
          } else if (zLoad + 1 == i32(P.nnz)) {
            let pidx = ((uz >> 1u) * P.nny + uy) * P.stride + ux;
            POUT[pidx] = pack2f16(pv.x, 0.0, scPout);
            POUT[pidx + nPlaneP] = pack2f16(pv.y, 0.0, scPout);
            POUT[pidx + 2u * nPlaneP] = pack2f16(pv.z, 0.0, scPout);
          }
          ` : `
          let idxO = (uz * P.nny + uy) * P.stride + ux;
          POUT[idxO] = pv.x; POUT[idxO + P.nPlane] = pv.y; POUT[idxO + 2u * P.nPlane] = pv.z;
          `}
        }
      }
      suX[nxtOff + t] = pv.x; suY[nxtOff + t] = pv.y; suZ[nxtOff + t] = pv.z;
    }
    workgroupBarrier();

    if (validXY) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      let se = hadamardEnergy(
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]));
      ${f16E ? `
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      accPKP += select(ep.x, ep.y, (ez & 1) != 0) * ${invE} * se;
      ` : 'accPKP += E[u32(ez) * eSlice + eXY] * se;'}
    }
    workgroupBarrier();
    curSlot = nxtSlot;
  }

  suX[lidx] = accPKP;
  suY[lidx] = accPR;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) { suX[lidx] += suX[lidx + s]; suY[lidx] += suY[lidx + s]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(suX[0], suY[0], 0.0, 0.0);
  }
}`;
}

// ---------------------------------------------------------------------------
// 6. Fused Ping-Pong v_out = v_in + alpha*z + AE + variational stats (f.v, v^T K v)
//    VIN and VOUT ALWAYS stay f32! Supports Z-paired f16 for Z, E, AE (sqrt(AE)).
// ---------------------------------------------------------------------------
export function vUpdateAEStatsShader(nu, {
  doUpdate = true, bz = 16, f16Z = false, f16E = false, eScale = 16384.0,
  f16AE = false, aeScale = 32768.0, scZSlot = SL_FAST.SC_Z_CUR,
} = {}) {
  const invE = (1 / eScale).toPrecision(9);
  const aeScStr = aeScale.toPrecision(9);
  return /* wgsl */`
struct UpdU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sRZ: u32, sPQ: u32, invCref: f32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: UpdU;
@group(0) @binding(1) var<storage, read> VIN: array<f32>;
${doUpdate ? `@group(0) @binding(2) var<storage, read> Z: array<${f16Z ? 'u32' : 'f32'}>;` : ''}
@group(0) @binding(3) var<storage, read> E: array<${f16E ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
${doUpdate ? '@group(0) @binding(5) var<storage, read> S: array<f32>;' : ''}
${doUpdate ? '@group(0) @binding(6) var<storage, read_write> VOUT: array<f32>;' : ''}
@group(0) @binding(7) var<storage, read_write> AE: array<${f16AE ? 'u32' : 'f32'}>;
@group(0) @binding(8) var<storage, read_write> PART: array<vec4f>;
${LOAD_UNIFORM}
${F16_HELPERS}
${hadamardCode(nu)}
${doUpdate ? leanNodeLoadFn('loadZRaw', 'Z', f16Z) : ''}

var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;

fn loadAndUpd(ix: i32, iy: i32, iz: i32, own: bool, alpha: f32, accFV: ptr<function, f32>${doUpdate && f16Z ? ', nPlaneP: u32, invScZ: f32' : ''}) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) {
    return vec3f(0.0);
  }
  let ux = u32(ix); let uy = u32(iy); let uz = u32(iz);
  let m = nodeMask(&MASK, ux, uy, uz, P.nnx, P.nny);
  let idx = (uz * P.nny + uy) * P.stride + ux;
  var v = vec3f(VIN[idx], VIN[idx + P.nPlane], VIN[idx + 2u * P.nPlane]);
  ${doUpdate ? `if (alpha != 0.0) { v += alpha * loadZRaw(ix, iy, iz${f16Z ? ', nPlaneP, invScZ' : ''}); }` : ''}
  v *= m;
  if (own) {
    ${doUpdate ? 'VOUT[idx] = v.x; VOUT[idx + P.nPlane] = v.y; VOUT[idx + 2u * P.nPlane] = v.z;' : ''}
    *accFV += dot(loadAt(ux, uy, uz), v);
  }
  return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${bz}u); let bz1 = min(bz0 + ${bz}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let eXY = u32(ey) * P.nex + u32(ex);
  let eSlice = P.nex * P.ney;

  var alpha = 0.0;
  ${doUpdate ? `
  let num = S[P.sRZ];
  let den = S[P.sPQ];
  if (den > 0.0 && num > 0.0) {
    let k = num / den;
    if (abs(k) < 3.0e38) { alpha = k; }
  }
  ` : ''}
  ${doUpdate && f16Z ? `let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u); let invScZ = 1.0 / max(S[${scZSlot}u], 1e-30);` : ''}
  ${f16AE ? 'var aeEven = 0.0;' : ''}

  var accFV = 0.0;
  var accVKV = 0.0;

  for (var t = lidx; t < 289u; t += 256u) {
    let tx = i32(t % 17u); let ty = i32(t / 17u);
    let own = (tx < 16 || bx + tx == i32(P.nex)) && (ty < 16 || by + ty == i32(P.ney));
    let v = loadAndUpd(bx + tx, by + ty, bz0, own, alpha, &accFV${doUpdate && f16Z ? ', nPlaneP, invScZ' : ''});
    suX[t] = v.x; suY[t] = v.y; suZ[t] = v.z;
  }
  workgroupBarrier();

  var curSlot = 0u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let ownZ = (ez + 1 < bz1) || (ez + 1 == i32(P.nez));
    for (var t = lidx; t < 289u; t += 256u) {
      let tx = i32(t % 17u); let ty = i32(t / 17u);
      let own = ownZ && (tx < 16 || bx + tx == i32(P.nex)) && (ty < 16 || by + ty == i32(P.ney));
      let v = loadAndUpd(bx + tx, by + ty, ez + 1, own, alpha, &accFV${doUpdate && f16Z ? ', nPlaneP, invScZ' : ''});
      suX[nxtOff + t] = v.x; suY[nxtOff + t] = v.y; suZ[nxtOff + t] = v.z;
    }
    workgroupBarrier();

    if (validXY) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      let se = hadamardEnergy(
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]));
      ${f16E ? `
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      let Ee = select(ep.x, ep.y, (ez & 1) != 0) * ${invE};
      ` : 'let Ee = E[u32(ez) * eSlice + eXY];'}
      let aeVal = Ee * Ee * se * P.invCref;
      ${f16AE ? `
      let sa = sqrt(max(aeVal, 0.0));
      if ((ez & 1) == 0) {
        aeEven = sa;
      } else {
        AE[(u32(ez) >> 1u) * eSlice + eXY] = pack2f16(aeEven, sa, ${aeScStr});
      }
      ` : 'AE[u32(ez) * eSlice + eXY] = aeVal;'}
      accVKV += Ee * se;
    }
    workgroupBarrier();
    curSlot = nxtSlot;
  }

  suX[lidx] = accFV;
  suY[lidx] = accVKV;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) { suX[lidx] += suX[lidx + s]; suY[lidx] += suY[lidx + s]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(suX[0], suY[0], 0.0, 0.0);
  }
}`;
}

// ---------------------------------------------------------------------------
// 7. Coarse E Pooling (Rediscretization: E_C = 2 * mean(8 children) = 0.25 * sum)
// ---------------------------------------------------------------------------
export function poolEShader({ f16F = false, f16C = false, eScaleF = 16384.0, eScaleC = 8192.0 } = {}) {
  const invF = (1 / eScaleF).toPrecision(9);
  const scC = eScaleC.toPrecision(9);
  if (!f16F && !f16C) {
    return /* wgsl */`
struct PoolU { nxc: u32, nyc: u32, nzc: u32, nc: u32 };
@group(0) @binding(0) var<uniform> P: PoolU;
@group(0) @binding(1) var<storage, read> EF: array<f32>;
@group(0) @binding(2) var<storage, read_write> EC: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let ec = g.x + g.y * nw.x * 256u;
  if (ec >= P.nc) { return; }
  let cx = ec % P.nxc;
  let cy = (ec / P.nxc) % P.nyc;
  let cz = ec / (P.nxc * P.nyc);
  let fx = 2u * P.nxc;
  let fy = 2u * P.nyc;
  let fxy = fx * fy;
  let base = (2u * cz * fy + 2u * cy) * fx + 2u * cx;
  let s = EF[base] + EF[base + 1u]
        + EF[base + fx] + EF[base + fx + 1u]
        + EF[base + fxy] + EF[base + fxy + 1u]
        + EF[base + fxy + fx] + EF[base + fxy + fx + 1u];
  EC[ec] = 0.25 * s;
}`;
  }
  return /* wgsl */`
struct PoolU { nxc: u32, nyc: u32, nzc: u32, nc: u32 };
@group(0) @binding(0) var<uniform> P: PoolU;
@group(0) @binding(1) var<storage, read> EF: array<${f16F ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read_write> EC: array<${f16C ? 'u32' : 'f32'}>;
${F16_HELPERS}
fn poolOne(cx: u32, cy: u32, cz: u32) -> f32 {
  let fx = 2u * P.nxc;
  let fy = 2u * P.nyc;
  let fxy = fx * fy;
  ${f16F ? `
  let base = cz * fxy + (2u * cy) * fx + 2u * cx;
  let v0 = unpack2x16float(EF[base]);
  let v1 = unpack2x16float(EF[base + 1u]);
  let v2 = unpack2x16float(EF[base + fx]);
  let v3 = unpack2x16float(EF[base + fx + 1u]);
  let s = (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);
  return (0.25 * ${invF}) * s;
  ` : `
  let base = (2u * cz * fy + 2u * cy) * fx + 2u * cx;
  let s = EF[base] + EF[base + 1u]
        + EF[base + fx] + EF[base + fx + 1u]
        + EF[base + fxy] + EF[base + fxy + 1u]
        + EF[base + fxy + fx] + EF[base + fxy + fx + 1u];
  return 0.25 * s;
  `}
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let id = g.x + g.y * nw.x * 256u;
  ${f16C ? `
  let ncP = P.nc >> 1u;
  if (id >= ncP) { return; }
  let cx = id % P.nxc;
  let cy = (id / P.nxc) % P.nyc;
  let czp = id / (P.nxc * P.nyc);
  let e0 = poolOne(cx, cy, 2u * czp);
  let e1 = poolOne(cx, cy, 2u * czp + 1u);
  EC[id] = pack2f16(e0, e1, ${scC});
  ` : `
  if (id >= P.nc) { return; }
  let cx = id % P.nxc;
  let cy = (id / P.nxc) % P.nyc;
  let cz = id / (P.nxc * P.nyc);
  EC[id] = poolOne(cx, cy, cz);
  `}
}`;
}

export function interpPackedEShader(designStruct, helpers, { eScale = 16384.0 } = {}) {
  const scStr = eScale.toPrecision(9);
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> E: array<u32>;
${helpers}
${F16_HELPERS}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let id = g.x + g.y * nw.x * 256u;
  let nP = P.n >> 1u;
  if (id >= nP) { return; }
  let sxy = P.nex * P.ney;
  let zp = id / sxy;
  let rem = id - zp * sxy;
  let i0 = (2u * zp) * sxy + rem;
  let i1 = i0 + sxy;
  E[id] = pack2f16(Ei(PHI[i0]), Ei(PHI[i1]), ${scStr});
}`;
}

// ---------------------------------------------------------------------------
// 8. Coarsest-Level Direct Solver (4x2x2 = 135 DOFs, supports up to 1024 DOFs)
//    Optimized Cholesky: SMEM pivot + SMEM mask + 1 storageBarrier/col instead of 3!
// ---------------------------------------------------------------------------
export function coarseFactorRediscShader() {
  return /* wgsl */`
struct CoarseU {
  nex: u32, ney: u32, nez: u32, n: u32,
  nnx: u32, nny: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: CoarseU;
@group(0) @binding(1) var<storage, read_write> L: array<f32>;
@group(0) @binding(2) var<storage, read> EC: array<f32>;
@group(0) @binding(3) var<storage, read> K0: array<f32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;

var<workgroup> maxd: f32;
var<workgroup> sing: u32;
var<workgroup> od: array<f32, 1024>;
var<workgroup> colK: array<f32, 1024>;

fn dofMask(i: u32) -> f32 {
  let node = i / 3u;
  let d = i % 3u;
  let ix = node % P.nnx;
  let iy = (node / P.nnx) % P.nny;
  let iz = node / (P.nnx * P.nny);
  let ms = (P.nnx + 7u) >> 3u;
  let w = MASK[(iz * P.nny + iy) * ms + (ix >> 3u)];
  let b = (w >> ((ix & 7u) * 4u)) & 7u;
  return f32((b >> d) & 1u);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = P.n;
  let tri = n * (n + 1u) / 2u;
  for (var t = lid; t < tri; t += 256u) { L[t] = 0.0; }
  storageBarrier(); workgroupBarrier();

  let nex = i32(P.nex); let ney = i32(P.ney); let nez = i32(P.nez);
  let nnx = P.nnx; let nny = P.nny;
  for (var i = lid; i < n; i += 256u) {
    if (dofMask(i) < 0.5) { continue; }
    let node = i / 3u; let d = i % 3u;
    let ix = i32(node % nnx); let iy = i32((node / nnx) % nny); let iz = i32(node / (nnx * nny));
    let ro = i * (i + 1u) / 2u;
    for (var a = 0u; a < 8u; a++) {
      let ex = ix - i32(a & 1u); let ey = iy - i32((a >> 1u) & 1u); let ez = iz - i32(a >> 2u);
      if (ex < 0 || ey < 0 || ez < 0 || ex >= nex || ey >= ney || ez >= nez) { continue; }
      let e = u32((ez * ney + ey) * nex + ex);
      let Ee = EC[e];
      let n0 = (u32(ez) * nny + u32(ey)) * nnx + u32(ex);
      let row = 3u * a + d;
      for (var c = 0u; c < 24u; c++) {
        let b = c / 3u;
        let col = 3u * (n0 + (b & 1u) + ((b >> 1u) & 1u) * nnx + (b >> 2u) * nnx * nny) + (c % 3u);
        if (col <= i && dofMask(col) > 0.5) {
          L[ro + col] += Ee * K0[row * 24u + c];
        }
      }
    }
  }
  storageBarrier(); workgroupBarrier();

  for (var i = lid; i < n; i += 256u) { od[i] = L[i * (i + 1u) / 2u + i]; }
  workgroupBarrier();
  if (lid == 0u) {
    var m = 0.0;
    for (var i = 0u; i < n; i++) { m = max(m, od[i]); }
    maxd = m;
  }
  workgroupBarrier();
  let thr = 1e-7 * workgroupUniformLoad(&maxd);

  for (var i = lid; i < n; i += 256u) {
    let ro = i * (i + 1u) / 2u;
    if (od[i] < thr || od[i] == 0.0) {
      for (var j = 0u; j < i; j++) { L[ro + j] = 0.0; }
      L[ro + i] = 1.0;
    } else {
      for (var j = 0u; j < i; j++) {
        if (od[j] < thr || od[j] == 0.0) { L[ro + j] = 0.0; }
      }
    }
  }
  storageBarrier(); workgroupBarrier();

  for (var i = lid; i < n; i += 256u) { od[i] = L[i * (i + 1u) / 2u + i]; }
  workgroupBarrier();

  for (var k = 0u; k < n; k++) {
    let kd = k * (k + 1u) / 2u + k;
    if (lid == 0u) {
      let piv = L[kd];
      if (piv > 1e-4 * od[k]) { L[kd] = sqrt(piv); sing = 0u; }
      else { L[kd] = sqrt(max(od[k], 1e-12)); sing = 1u; }
    }
    storageBarrier(); workgroupBarrier();
    let dkk = L[kd];
    let dec = workgroupUniformLoad(&sing);
    for (var i = k + 1u + lid; i < n; i += 256u) {
      let idx = i * (i + 1u) / 2u + k;
      let v = select(L[idx] / dkk, 0.0, dec == 1u);
      L[idx] = v;
      colK[i] = v;
    }
    storageBarrier(); workgroupBarrier();

    let m = n - k - 1u;
    let pairs = m * (m + 1u) / 2u;
    for (var t = lid; t < pairs; t += 256u) {
      var r = u32((sqrt(8.0 * f32(t) + 1.0) - 1.0) * 0.5);
      if ((r + 1u) * (r + 2u) / 2u <= t) { r += 1u; }
      if (r * (r + 1u) / 2u > t) { r -= 1u; }
      let c = t - r * (r + 1u) / 2u;
      let i = k + 1u + r;
      let j = k + 1u + c;
      L[i * (i + 1u) / 2u + j] -= colK[i] * colK[j];
    }
    storageBarrier(); workgroupBarrier();
  }
}`;
}

export function coarseSolveRediscShader() {
  return /* wgsl */`
struct CoarseU {
  nex: u32, ney: u32, nez: u32, n: u32,
  nnx: u32, nny: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: CoarseU;
@group(0) @binding(1) var<storage, read> L: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> X: array<f32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;

var<workgroup> y: array<f32, 1024>;

fn dofInfo(i: u32) -> vec2u {
  let node = i / 3u;
  let d = i % 3u;
  let ix = node % P.nnx;
  let iy = (node / P.nnx) % P.nny;
  let iz = node / (P.nnx * P.nny);
  let soa = (iz * P.nny + iy) * P.stride + ix + d * P.nPlane;
  let ms = (P.nnx + 7u) >> 3u;
  let w = MASK[(iz * P.nny + iy) * ms + (ix >> 3u)];
  let bit = ((w >> ((ix & 7u) * 4u)) >> d) & 1u;
  return vec2u(soa, bit);
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = P.n;
  for (var i = lid; i < n; i += 128u) {
    let info = dofInfo(i);
    y[i] = B[info.x] * f32(info.y);
  }
  workgroupBarrier();

  for (var k = 0u; k < n; k++) {
    let kd = k * (k + 1u) / 2u + k;
    if (lid == 0u) { y[k] /= L[kd]; }
    workgroupBarrier();
    let yk = y[k];
    for (var i = k + 1u + lid; i < n; i += 128u) {
      y[i] -= L[i * (i + 1u) / 2u + k] * yk;
    }
    workgroupBarrier();
  }

  for (var kk = 0u; kk < n; kk++) {
    let k = n - 1u - kk;
    let ro = k * (k + 1u) / 2u;
    if (lid == 0u) { y[k] /= L[ro + k]; }
    workgroupBarrier();
    let yk = y[k];
    for (var i = lid; i < k; i += 128u) {
      y[i] -= L[ro + i] * yk;
    }
    workgroupBarrier();
  }

  for (var i = lid; i < n; i += 128u) {
    let info = dofInfo(i);
    X[info.x] = y[i] * f32(info.y);
  }
}`;
}

// ---------------------------------------------------------------------------
// 9. Reduction Finalizers, Scale Committer & Analytic-Load SoA Stats
// ---------------------------------------------------------------------------
export function reduceFinalFastShader() {
  return /* wgsl */`
struct U { nparts: u32, s0: i32, s1: i32, s2: i32, s3: i32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh: array<vec4f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec4f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { acc += PART[i]; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let r = sh[0];
    if (P.s0 >= 0) { S[P.s0] = r.x; }
    if (P.s1 >= 0) { S[P.s1] = r.y; }
    if (P.s2 >= 0) { S[P.s2] = r.z; }
    if (P.s3 >= 0) { S[P.s3] = r.w; }
  }
}`;
}

export function reduceFinalVcycleShader() {
  return /* wgsl */`
struct U { nparts: u32, sRZ: i32, sRR: i32, updateScales: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
${F16_HELPERS}
var<workgroup> shSum: array<vec2f, 256>;
var<workgroup> shMax: array<vec2f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var aSum = vec2f(0.0);
  var aMax = vec2f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) {
    let v = PART[i];
    aSum += v.xy;
    aMax = max(aMax, v.zw);
  }
  shSum[lid] = aSum;
  shMax[lid] = aMax;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      shSum[lid] += shSum[lid + s];
      shMax[lid] = max(shMax[lid], shMax[lid + s]);
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    if (P.sRZ >= 0) { S[P.sRZ] = shSum[0].x; }
    if (P.sRR >= 0) { S[P.sRR] = shSum[0].y; }
    if (P.updateScales != 0u) {
      S[${SL_FAST.SC_R_NXT}u] = pow2ScaleFromMax(4.0, shMax[0].x, S[${SL_FAST.SC_R_CUR}u]);
      S[${SL_FAST.SC_Z_NXT}u] = pow2ScaleFromMax(4.0, shMax[0].y, S[${SL_FAST.SC_Z_CUR}u]);
    }
  }
}`;
}

export function reduceFinalCgEnergyShader() {
  return /* wgsl */`
struct U { nparts: u32, sPQ: u32, sPR: u32, sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh: array<vec2f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec2f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { acc += PART[i].xy; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    S[P.sPQ] = sh[0].x;
    let prevOpen = S[P.sPrevOpen];
    let rzPrev = S[P.sPrevRZ];
    let rzCur = S[P.sCurRZ];
    var hasBeta = false;
    if (prevOpen < 0.5 && rzPrev > 0.0 && rzCur > 0.0) {
      let b = rzCur / rzPrev;
      if (b > 0.0 && b < 4.0) { hasBeta = true; }
    }
    S[P.sPR] = select(rzCur, sh[0].y, hasBeta);
  }
}`;
}

export function commitScalesShader() {
  return /* wgsl */`
struct U { mode: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@compute @workgroup_size(1)
fn main() {
  if ((P.mode & 1u) != 0u) { S[${SL_FAST.SC_P_IN}u] = S[${SL_FAST.SC_Z_CUR}u]; }
  if ((P.mode & 2u) != 0u) { S[${SL_FAST.SC_R_CUR}u] = S[${SL_FAST.SC_R_NXT}u]; }
  if ((P.mode & 4u) != 0u) { S[${SL_FAST.SC_Z_CUR}u] = S[${SL_FAST.SC_Z_NXT}u]; }
  if ((P.mode & 8u) != 0u) {
    S[${SL_FAST.SC_R_CUR}u] = min(S[${SL_FAST.SC_R_CUR}u], S[${SL_FAST.SC_R_OPEN}u]);
    S[${SL_FAST.SC_Z_CUR}u] = min(S[${SL_FAST.SC_Z_CUR}u], S[${SL_FAST.SC_Z_OPEN}u]);
  }
}`;
}

export function reduceFinalStatsShader() {
  return /* wgsl */`
struct U {
  nparts: u32, base: u32, rrSlot: u32, gslot: u32,
  ffslot: u32, gmax: f32, sPrevOpen: u32, sPrevRZ: u32,
  sPR: u32, commitScales: u32, p1: u32, p2: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh: array<vec2f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec2f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { acc += PART[i].xy; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let fv = sh[0].x;
    let vKv = sh[0].y;
    S[P.base] = fv;
    S[P.base + 1u] = fv - vKv;
    S[P.base + 2u] = S[P.rrSlot];
    var gateOpen = false;
    var wasPrevOpen = false;
    if (P.sPrevOpen > 0u) {
      wasPrevOpen = S[P.sPrevOpen] > 0.5;
      let rz = S[P.gslot];
      let ok = rz <= P.gmax * S[P.ffslot];
      let badOrth = (P.sPR > 0u) && (S[P.sPR] <= 0.05 * rz);
      gateOpen = ok;
      S[P.sPrevOpen] = select(0.0, 1.0, ok || badOrth);
      S[P.sPrevRZ] = rz;
    }
    if (P.commitScales != 0u) {
      S[${SL_FAST.SC_P_IN}u] = S[${SL_FAST.SC_Z_CUR}u];
      if (wasPrevOpen && !gateOpen) {
        S[${SL_FAST.SC_R_OPEN}u] = S[${SL_FAST.SC_R_NXT}u];
        S[${SL_FAST.SC_Z_OPEN}u] = S[${SL_FAST.SC_Z_NXT}u];
      }
      if (gateOpen) {
        S[${SL_FAST.SC_R_CUR}u] = min(S[${SL_FAST.SC_R_NXT}u], S[${SL_FAST.SC_R_OPEN}u]);
        S[${SL_FAST.SC_Z_CUR}u] = min(S[${SL_FAST.SC_Z_NXT}u], S[${SL_FAST.SC_Z_OPEN}u]);
      } else {
        S[${SL_FAST.SC_R_CUR}u] = S[${SL_FAST.SC_R_NXT}u];
        S[${SL_FAST.SC_Z_CUR}u] = S[${SL_FAST.SC_Z_NXT}u];
      }
    }
  }
}`;
}

export function cgXpbyDotShader({ f16P = false, f16Z = false, f16R = false } = {}) {
  const anyF16 = f16P || f16Z || f16R;
  if (!anyF16) {
    return /* wgsl */`
struct U { n: u32, sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> PBUF: array<f32>;
@group(0) @binding(3) var<storage, read> Z: array<f32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let prevOpen = S[P.sPrevOpen];
  let rzPrev = S[P.sPrevRZ];
  let rzCur = S[P.sCurRZ];
  var beta = 0.0;
  if (prevOpen < 0.5 && rzPrev > 0.0 && rzCur > 0.0) {
    let b = rzCur / rzPrev;
    if (b > 0.0 && b < 4.0) { beta = b; }
  }
  let chunk = ((P.n + nw.x - 1u) / nw.x + 255u) & (~255u);
  let i0 = wid.x * chunk;
  let i1 = min(i0 + chunk, P.n);
  var acc = 0.0;
  if (beta == 0.0) {
    for (var i = i0 + lid; i < i1; i += 256u) {
      let zi = Z[i];
      PBUF[i] = zi;
      acc += zi * R[i];
    }
  } else {
    for (var i = i0 + lid; i < i1; i += 256u) {
      let pi = Z[i] + beta * PBUF[i];
      PBUF[i] = pi;
      acc += pi * R[i];
    }
  }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[wid.x] = vec4f(sh[0], 0.0, 0.0, 0.0); }
}`;
  }
  return /* wgsl */`
struct U {
  n: u32, sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> PBUF: array<${f16P ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> Z: array<${f16Z ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> R: array<${f16R ? 'u32' : 'f32'}>;
@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;
${F16_HELPERS}
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let prevOpen = S[P.sPrevOpen];
  let rzPrev = S[P.sPrevRZ];
  let rzCur = S[P.sCurRZ];
  var beta = 0.0;
  if (prevOpen < 0.5 && rzPrev > 0.0 && rzCur > 0.0) {
    let b = rzCur / rzPrev;
    if (b > 0.0 && b < 4.0) { beta = b; }
  }
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  ${f16Z ? `let invScZ = 1.0 / max(S[${SL_FAST.SC_Z_CUR}u], 1e-30);` : ''}
  ${f16P ? `let invScPin = 1.0 / max(S[${SL_FAST.SC_P_IN}u], 1e-30); let scPout = S[${SL_FAST.SC_Z_CUR}u];` : ''}
  ${f16R ? `let invScR = 1.0 / max(S[${SL_FAST.SC_R_CUR}u], 1e-30);` : ''}
  let chunk = ((nTotP + nw.x - 1u) / nw.x + 255u) & (~255u);
  let i0 = wid.x * chunk;
  let i1 = min(i0 + chunk, nTotP);
  var acc = 0.0;
  for (var i = i0 + lid; i < i1; i += 256u) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
    ${(!f16Z || !f16P || !f16R) ? 'let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;' : ''}
    ${f16Z ? 'let zv = unpack2x16float(Z[i]) * invScZ;' : 'let zv = vec2f(Z[fIdx0], select(0.0, Z[fIdx0 + sliceXY], has1));'}
    var pv = zv;
    if (beta != 0.0) {
      ${f16P ? 'let pin = unpack2x16float(PBUF[i]) * invScPin;' : 'let pin = vec2f(PBUF[fIdx0], select(0.0, PBUF[fIdx0 + sliceXY], has1));'}
      pv = zv + beta * pin;
    }
    ${f16P
      ? 'PBUF[i] = pack2f16(pv.x, select(0.0, pv.y, has1), scPout);'
      : 'PBUF[fIdx0] = pv.x; if (has1) { PBUF[fIdx0 + sliceXY] = pv.y; }'}
    ${f16R ? 'let rv = unpack2x16float(R[i]) * invScR;' : 'let rv = vec2f(R[fIdx0], select(0.0, R[fIdx0 + sliceXY], has1));'}
    acc += pv.x * rv.x + select(0.0, pv.y * rv.y, has1);
  }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[wid.x] = vec4f(sh[0], 0.0, 0.0, 0.0); }
}`;
}

export function nodalCopyShader({ f16Dst = false, f16Src = false, scDstSlot = SL_FAST.SC_Z_CUR, scSrcSlot = SL_FAST.SC_Z_CUR } = {}) {
  return /* wgsl */`
struct U { nny: u32, nnz: u32, stride: u32, nPlane: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> Y: array<${f16Dst ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read> X: array<${f16Src ? 'u32' : 'f32'}>;
${(f16Dst || f16Src) ? '@group(0) @binding(3) var<storage, read> S: array<f32>;' : ''}
${F16_HELPERS}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let step = nw.x * 256u;
  ${f16Src ? `let invScX = 1.0 / max(S[${scSrcSlot}u], 1e-30);` : ''}
  ${f16Dst ? `let scY = S[${scDstSlot}u];` : ''}
  for (var i = wid.x * 256u + lid; i < nTotP; i += step) {
    ${f16Dst && f16Src && scDstSlot === scSrcSlot ? 'Y[i] = X[i];' : `
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
    ${(!f16Dst || !f16Src) ? 'let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;' : ''}
    ${f16Src ? 'let xv = unpack2x16float(X[i]) * invScX;' : 'let xv = vec2f(X[fIdx0], select(0.0, X[fIdx0 + sliceXY], has1));'}
    ${f16Dst ? 'Y[i] = pack2f16(xv.x, select(0.0, xv.y, has1), scY);' : 'Y[fIdx0] = xv.x; if (has1) { Y[fIdx0 + sliceXY] = xv.y; }'}
    `}
  }
}`;
}

export function nodalDotShader({ f16A = false, f16B = false, scASlot = SL_FAST.SC_P_IN, scBSlot = SL_FAST.SC_Z_CUR } = {}) {
  return /* wgsl */`
struct U { nny: u32, nnz: u32, stride: u32, nPlane: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> A: array<${f16A ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read> B: array<${f16B ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read_write> PART: array<vec4f>;
${(f16A || f16B) ? '@group(0) @binding(4) var<storage, read> S: array<f32>;' : ''}
var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let chunk = ((nTotP + nw.x - 1u) / nw.x + 255u) & (~255u);
  let i0 = wid.x * chunk;
  let i1 = min(i0 + chunk, nTotP);
  ${f16A ? `let invScA = 1.0 / max(S[${scASlot}u], 1e-30);` : ''}
  ${f16B ? `let invScB = 1.0 / max(S[${scBSlot}u], 1e-30);` : ''}
  var acc = 0.0;
  for (var i = i0 + lid; i < i1; i += 256u) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
    ${(!f16A || !f16B) ? 'let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;' : ''}
    ${f16A ? 'let av = unpack2x16float(A[i]) * invScA;' : 'let av = vec2f(A[fIdx0], select(0.0, A[fIdx0 + sliceXY], has1));'}
    ${f16B ? 'let bv = unpack2x16float(B[i]) * invScB;' : 'let bv = vec2f(B[fIdx0], select(0.0, B[fIdx0 + sliceXY], has1));'}
    acc += av.x * bv.x + select(0.0, av.y * bv.y, has1);
  }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[wid.x] = vec4f(sh[0], 0.0, 0.0, 0.0); }
}`;
}

export function nodalAxpyXpbyShader({
  mode = 'axpy', f16Y = false, f16X = false,
  scYInSlot = SL_FAST.SC_P_IN, scYOutSlot = SL_FAST.SC_Z_CUR, scXSlot = SL_FAST.SC_Z_CUR,
} = {}) {
  return /* wgsl */`
struct U {
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sNum: u32, sDen: u32, sgn: f32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<${f16Y ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> X: array<${f16X ? 'u32' : 'f32'}>;
${F16_HELPERS}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let num = S[P.sNum];
  let den = S[P.sDen];
  var c = 0.0;
  if (abs(den) > 1e-35) {
    let k = P.sgn * (num / den);
    if (abs(k) < 3.0e38) { c = k; }
  }
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let step = nw.x * 256u;
  ${f16Y ? `let invScYin = 1.0 / max(S[${scYInSlot}u], 1e-30); let scYout = S[${scYOutSlot}u];` : ''}
  ${f16X ? `let invScX = 1.0 / max(S[${scXSlot}u], 1e-30);` : ''}
  for (var i = wid.x * 256u + lid; i < nTotP; i += step) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
    ${(!f16Y || !f16X) ? 'let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;' : ''}
    ${f16Y ? 'let yv = unpack2x16float(Y[i]) * invScYin;' : 'let yv = vec2f(Y[fIdx0], select(0.0, Y[fIdx0 + sliceXY], has1));'}
    ${f16X ? 'let xv = unpack2x16float(X[i]) * invScX;' : 'let xv = vec2f(X[fIdx0], select(0.0, X[fIdx0 + sliceXY], has1));'}
    let ov = ${mode === 'xpby' ? 'xv + c * yv' : 'yv + c * xv'};
    ${f16Y ? 'Y[i] = pack2f16(ov.x, select(0.0, ov.y, has1), scYout);' : 'Y[fIdx0] = ov.x; if (has1) { Y[fIdx0 + sliceXY] = ov.y; }'}
  }
}`;
}

export function soaStatsShader({ f16R = false } = {}) {
  return /* wgsl */`
struct GridU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: GridU;
@group(0) @binding(1) var<storage, read_write> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<${f16R ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
${f16R ? '@group(0) @binding(5) var<storage, read> S: array<f32>;' : ''}
${LOAD_UNIFORM}

var<workgroup> sh: array<vec4f, 256>;

fn nodeMaskLocal(ix: u32, iy: u32, iz: u32) -> vec3f {
  let ms = (P.nnx + 7u) >> 3u;
  let w = MASK[(iz * P.nny + iy) * ms + (ix >> 3u)];
  let b = (w >> ((ix & 7u) * 4u)) & 7u;
  return vec3f(f32(b & 1u), f32((b >> 1u) & 1u), f32((b >> 2u) & 1u));
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nn = P.nnx * P.nny * P.nnz;
  let nxy = P.nnx * P.nny;
  ${f16R ? `let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u); let invScR = 1.0 / max(S[${SL_FAST.SC_R_CUR}u], 1e-30);` : ''}
  var acc = vec4f(0.0);
  let step = nw.x * 256u;
  for (var gid = wid.x * 256u + lid; gid < nn; gid += step) {
    let ix = gid % P.nnx;
    let iy = (gid / P.nnx) % P.nny;
    let iz = gid / nxy;
    let m = nodeMaskLocal(ix, iy, iz);
    let idx = (iz * P.nny + iy) * P.stride + ix;
    let v = vec3f(V[idx], V[idx + P.nPlane], V[idx + 2u * P.nPlane]) * m;
    ${f16R ? `
    let pidx = ((iz >> 1u) * P.nny + iy) * P.stride + ix;
    let px = unpack2x16float(R[pidx]);
    let py = unpack2x16float(R[pidx + nPlaneP]);
    let pz = unpack2x16float(R[pidx + 2u * nPlaneP]);
    let odd = (iz & 1u) != 0u;
    let r = vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invScR * m;
    ` : 'let r = vec3f(R[idx], R[idx + P.nPlane], R[idx + 2u * P.nPlane]) * m;'}
    let f = loadAt(ix, iy, iz) * m;
    acc += vec4f(dot(f, v), dot(r, v), dot(r, r), 0.0);
  }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[wid.x] = sh[0]; }
}`;
}

// ===========================================================================
// Phase 3 + Phase 4: Fast 3D Design Step Kernels (lean zero-spill!)
// ===========================================================================

export function diffusionWeights(passes, w) {
  let k = [1.0];
  for (let p = 0; p < passes; p++) {
    const nxt = new Array(k.length + 2).fill(0);
    for (let i = 0; i < k.length; i++) {
      nxt[i] += k[i] * w;
      nxt[i + 1] += k[i] * (1.0 - 2.0 * w);
      nxt[i + 2] += k[i] * w;
    }
    k = nxt;
  }
  const out = new Float64Array(passes + 1);
  for (let r = 0; r <= passes; r++) out[r] = k[passes + r];
  return out;
}

function blurTapConsts(passes, w) {
  const kw = diffusionWeights(passes, w);
  const lines = [];
  for (let r = 0; r <= passes; r++) {
    lines.push(`const KW_${r}: f32 = ${kw[r].toPrecision(9)};`);
  }
  return lines.join('\n');
}

function blurTapExpr(passes, arr, centerExpr, strideExpr = '1u') {
  const parts = [`KW_0 * ${arr}[${centerExpr}]`];
  for (let r = 1; r <= passes; r++) {
    const off = strideExpr === '1u' ? `${r}u` : `(${r}u * ${strideExpr})`;
    parts.push(`KW_${r} * (${arr}[${centerExpr} - ${off}] + ${arr}[${centerExpr} + ${off}])`);
  }
  return parts.join(' + ');
}

function blurTapExprPackedU32(passes, arr, centerExpr, strideExpr = '32u') {
  const parts = [`KW_0 * unpack2x16float(${arr}[${centerExpr}])`];
  for (let r = 1; r <= passes; r++) {
    const off = `(${r}u * ${strideExpr})`;
    parts.push(`KW_${r} * (unpack2x16float(${arr}[${centerExpr} - ${off}]) + unpack2x16float(${arr}[${centerExpr} + ${off}]))`);
  }
  return parts.join(' + ');
}

const REFLECT_FN = /* wgsl */`
fn reflectIdx(idx: i32, lim: i32) -> u32 {
  var q = idx;
  loop {
    if (q < 0) { q = -1 - q; }
    else if (q >= lim) { q = 2 * lim - 1 - q; }
    else { break; }
  }
  return u32(q);
}
`;

function aeLoadFnCode(f16AE, aeScale) {
  const invAE = (1 / aeScale).toPrecision(9);
  if (!f16AE) {
    return /* wgsl */`
fn loadAE(ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  return AE[ez * sxy + ey * P.nex + ex];
}
`;
  }
  return /* wgsl */`
const AE_INV_SC: f32 = ${invAE};
fn loadAE(ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  let pair = unpack2x16float(AE[(ez >> 1u) * sxy + ey * P.nex + ex]);
  let sa = select(pair.x, pair.y, (ez & 1u) != 0u) * AE_INV_SC;
  return sa * sa;
}
`;
}

const PAD_UNIFORM = /* wgsl */`
struct PadU { x0: u32, x1: u32, y0: u32, y1: u32, z0: u32, z1: u32, en: u32, p0: u32 };
@group(0) @binding(8) var<uniform> PAD: PadU;
fn inPad(ex: u32, ey: u32, ez: u32) -> bool {
  return PAD.en != 0u && ex >= PAD.x0 && ex <= PAD.x1 && ey >= PAD.y0 && ey <= PAD.y1 && ez >= PAD.z0 && ez <= PAD.z1;
}
`;

export function stampPadShader(designStruct) {
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
${PAD_UNIFORM}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= P.n || PAD.en == 0u) { return; }
  let sxy = P.nex * P.ney;
  let ex = i % P.nex; let ey = (i / P.nex) % P.ney; let ez = i / sxy;
  if (inPad(ex, ey, ez)) { PHI[i] = 1.0; }
}`;
}

// Moving the prescribed load pad: the pad is a constraint laid over the design, not part of it. 'restore' writes
// back the design values that were under the previous pad box; 'save' stores the values under the new box and then
// sets the box to solid. Box-local index j = x + sx * (y + sy * z).
export function padMoveShader(designStruct, mode) {
  const restore = mode === 'restore';
  return /* wgsl */`
${designStruct}
struct PMU { ox0: u32, ox1: u32, oy0: u32, oy1: u32, oz0: u32, oz1: u32, oen: u32, op: u32,
             nx0: u32, nx1: u32, ny0: u32, ny1: u32, nz0: u32, nz1: u32, nen: u32, np: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> SAVE: array<f32>;
@group(0) @binding(9) var<uniform> PM: PMU;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let j = g.x + g.y * nw.x * 256u;
  ${restore
    ? 'let en = PM.oen; let x0 = PM.ox0; let x1 = PM.ox1; let y0 = PM.oy0; let y1 = PM.oy1; let z0 = PM.oz0; let z1 = PM.oz1;'
    : 'let en = PM.nen; let x0 = PM.nx0; let x1 = PM.nx1; let y0 = PM.ny0; let y1 = PM.ny1; let z0 = PM.nz0; let z1 = PM.nz1;'}
  if (en == 0u) { return; }
  let sx = x1 - x0 + 1u; let sy = y1 - y0 + 1u; let sz = z1 - z0 + 1u;
  if (j >= sx * sy * sz) { return; }
  let ex = x0 + j % sx; let ey = y0 + (j / sx) % sy; let ez = z0 + j / (sx * sy);
  let i = (ez * P.ney + ey) * P.nex + ex;
  ${restore ? 'PHI[i] = SAVE[j];' : 'SAVE[j] = PHI[i]; PHI[i] = 1.0;'}
}`;
}

// D1. Fused sds_grad + optional active-set mask P_F + exact wide 1D X-blur + optional dobj
export function gradBlurXShader(designStruct, helpers, {
  passes = 5, w = 0.24, sdsMask = false, doObj = false, bz = 16,
  f16AE = false, aeScale = 32768.0, f16Out = false, gScale = 1.0, prw = false, usePad = false,
} = {}) {
  const useMask = !prw && sdsMask;
  const R = passes;
  const shSize = 256 + 2 * R;
  const gScStr = gScale.toPrecision(9);
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<${f16AE ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read_write> OUT: array<${f16Out ? 'u32' : 'f32'}>;
${useMask ? '@group(0) @binding(4) var<storage, read_write> FREE: array<u32>;' : ''}
${doObj ? '@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;' : ''}
${usePad ? PAD_UNIFORM : ''}
${helpers}
${F16_HELPERS}
${aeLoadFnCode(f16AE, aeScale)}
${blurTapConsts(passes, w)}
${REFLECT_FN}

var<workgroup> shG: array<f32, ${shSize}>;
${useMask ? 'var<workgroup> shFree: array<u32, 256>;' : ''}
${doObj ? `
var<workgroup> shR0: array<f32, 256>;
var<workgroup> shR1: array<f32, 256>;
var<workgroup> shR2: array<f32, 256>;
${prw ? 'var<workgroup> shR3: array<f32, 256>;' : ''}
` : ''}

fn gradAt(ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  ${usePad ? 'if (inPad(ex, ey, ez)) { return 0.0; }' : ''}
  let i = ez * sxy + ey * P.nex + ex;
  let ce = PHI[i];
  var lap = 0.0;
  if (ex > 0u) { lap += ce - PHI[i - 1u]; }
  if (ex + 1u < P.nex) { lap += ce - PHI[i + 1u]; }
  if (ey > 0u) { lap += ce - PHI[i - P.nex]; }
  if (ey + 1u < P.ney) { lap += ce - PHI[i + P.nex]; }
  if (ez > 0u) { lap += ce - PHI[i - sxy]; }
  if (ez + 1u < P.nez) { lap += ce - PHI[i + sxy]; }
  let e = Ei(ce); let de = dEi(ce);
  let g = -loadAE(ex, ey, ez, sxy) * de / (e * e) + ${prw ? '2.0 * P.nun * ce' : 'P.nun'} + P.gamn * (P.eps * lap + dpsi(ce) / P.eps);
  ${useMask ? 'let isAct = (ce <= 0.0 && g > 0.0) || (ce >= 1.0 && g < 0.0); return select(g, 0.0, isAct);' : 'return g;'}
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x;
  let bx = wid.x * 256u;
  let ey = wid.y;
  if (ey >= P.ney || bx >= P.nex) { return; }
  let tileW = min(256u, P.nex - bx);
  let bz0 = wid.z * ${bz}u;
  let bz1 = min(bz0 + ${bz}u, P.nez);
  let sxy = P.nex * P.ney;
  ${useMask ? 'let freeStride = (P.nex + 31u) >> 5u; let nWords = (tileW + 31u) >> 5u;' : ''}
  ${doObj ? (prw ? 'var accVol = 0.0; var accPer = 0.0; var accChi = 0.0; var accPhi = 0.0;' : 'var accVol = 0.0; var accPer = 0.0; var accPhi = 0.0;') : ''}
  ${f16Out ? 'var outEven = 0.0;' : ''}

  for (var ez = bz0; ez < bz1; ez++) {
    let rowBase = ez * sxy + ey * P.nex;
    ${useMask ? 'shFree[lx] = 0u;' : ''}
    if (lx < tileW) {
      let ex = bx + lx;
      let i = rowBase + ex;
      let ce = PHI[i];
      var lap = 0.0;
      ${doObj ? 'var edge = 0.0;' : ''}
      if (ex > 0u) { lap += ce - PHI[i - 1u]; }
      if (ex + 1u < P.nex) { let d = ce - PHI[i + 1u]; lap += d; ${doObj ? 'edge += d * d;' : ''} }
      if (ey > 0u) { lap += ce - PHI[i - P.nex]; }
      if (ey + 1u < P.ney) { let d = ce - PHI[i + P.nex]; lap += d; ${doObj ? 'edge += d * d;' : ''} }
      if (ez > 0u) { lap += ce - PHI[i - sxy]; }
      if (ez + 1u < P.nez) { let d = ce - PHI[i + sxy]; lap += d; ${doObj ? 'edge += d * d;' : ''} }
      let e = Ei(ce); let de = dEi(ce);
      let gRaw = -loadAE(ex, ey, ez, sxy) * de / (e * e) + ${prw ? '2.0 * P.nun * ce' : 'P.nun'} + P.gamn * (P.eps * lap + dpsi(ce) / P.eps);
      ${useMask ? `
      let isFree = !((ce <= 0.0 && gRaw > 0.0) || (ce >= 1.0 && gRaw < 0.0))${usePad ? ' && !inPad(ex, ey, ez)' : ''};
      shFree[lx] = select(0u, 1u, isFree);
      shG[lx + ${R}u] = select(0.0, gRaw, isFree);
      ` : usePad ? `shG[lx + ${R}u] = select(gRaw, 0.0, inPad(ex, ey, ez));` : `shG[lx + ${R}u] = gRaw;`}
      ${doObj ? (prw ? `
      let ce2 = ce * ce;
      accVol += P.nun * ce2;
      accPer += P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps);
      accChi += ce2;
      accPhi += ce;
      ` : `
      accVol += P.nun * ce;
      accPer += P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps);
      accPhi += ce;
      `) : ''}
    }
    if (lx < ${2 * R}u) {
      let t = select(lx, tileW + lx, lx >= ${R}u);
      let rx = reflectIdx(i32(bx) + i32(t) - ${R}, i32(P.nex));
      shG[t] = gradAt(rx, ey, ez, sxy);
    }
    workgroupBarrier();

    if (lx < tileW) {
      let c = lx + ${R}u;
      let blurred = ${blurTapExpr(passes, 'shG', 'c')};
      ${f16Out ? `
      if ((ez & 1u) == 0u) {
        outEven = blurred;
      } else {
        OUT[(ez >> 1u) * sxy + ey * P.nex + bx + lx] = pack2f16(outEven, blurred, ${gScStr});
      }
      ` : 'OUT[rowBase + bx + lx] = blurred;'}
    }
    ${useMask ? `
    if (lx < nWords) {
      var word = 0u;
      let b0 = lx * 32u;
      for (var b = 0u; b < 32u; b++) { word |= (shFree[b0 + b] << b); }
      FREE[(ez * P.ney + ey) * freeStride + (bx >> 5u) + lx] = word;
    }
    ` : ''}
    workgroupBarrier();
  }

  ${doObj ? `
  shR0[lx] = accVol; shR1[lx] = accPer; shR2[lx] = ${prw ? 'accChi' : 'accPhi'};
  ${prw ? 'shR3[lx] = accPhi;' : ''}
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lx < s) {
      shR0[lx] += shR0[lx + s];
      shR1[lx] += shR1[lx + s];
      shR2[lx] += shR2[lx + s];
      ${prw ? 'shR3[lx] += shR3[lx + s];' : ''}
    }
    workgroupBarrier();
  }
  if (lx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(shR0[0], shR1[0], shR2[0], ${prw ? 'shR3[0]' : '0.0'});
  }
  ` : ''}
}`;
}

// D2. Exact separable (2p+1)-tap 1D blur along axis 0 (X), 1 (Y), or 2 (Z).
export function blur1dWideShader(axis, designStruct, helpers, {
  passes = 5, w = 0.24, fuseScale = false, sdsUseHc = false, applyFreeMask = false,
  f16XY = false, f16AE = false, aeScale = 32768.0, gInvScale = 1.0, dScale = 1.0, prw = false, usePad = false,
} = {}) {
  const R = passes;
  const tapConsts = blurTapConsts(passes, w);

  if (axis === 0) {
    const shSize = 256 + 2 * R;
    if (!f16XY) {
      return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${tapConsts}
${REFLECT_FN}
var<workgroup> sh: array<f32, ${shSize}>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x;
  let bx = wid.x * 256u;
  let ey = wid.y;
  let ez = wid.z;
  if (bx >= P.nex || ey >= P.ney || ez >= P.nez) { return; }
  let tileW = min(256u, P.nex - bx);
  let rowBase = (ez * P.ney + ey) * P.nex;
  if (lx < tileW) { sh[lx + ${R}u] = X[rowBase + bx + lx]; }
  if (lx < ${2 * R}u) {
    let t = select(lx, tileW + lx, lx >= ${R}u);
    let rx = reflectIdx(i32(bx) + i32(t) - ${R}, i32(P.nex));
    sh[t] = X[rowBase + rx];
  }
  workgroupBarrier();
  if (lx < tileW) {
    let c = lx + ${R}u;
    Y[rowBase + bx + lx] = ${blurTapExpr(passes, 'sh', 'c')};
  }
}`;
    }
    return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
${F16_HELPERS}
${tapConsts}
${REFLECT_FN}
var<workgroup> sh: array<vec2f, ${shSize}>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x;
  let bx = wid.x * 256u;
  let ey = wid.y;
  let zp = wid.z;
  if (bx >= P.nex || ey >= P.ney || zp >= (P.nez >> 1u)) { return; }
  let tileW = min(256u, P.nex - bx);
  let rowBase = (zp * P.ney + ey) * P.nex;
  if (lx < tileW) { sh[lx + ${R}u] = unpack2x16float(X[rowBase + bx + lx]); }
  if (lx < ${2 * R}u) {
    let t = select(lx, tileW + lx, lx >= ${R}u);
    let rx = reflectIdx(i32(bx) + i32(t) - ${R}, i32(P.nex));
    sh[t] = unpack2x16float(X[rowBase + rx]);
  }
  workgroupBarrier();
  if (lx < tileW) {
    let c = lx + ${R}u;
    let out = ${blurTapExpr(passes, 'sh', 'c')};
    Y[rowBase + bx + lx] = pack2f16v(out, 1.0);
  }
}`;
  }

  const TILE = R <= 8 ? 64 : 32;
  const shSize = 32 * (TILE + 2 * R);
  if (axis === 1) {
    if (!f16XY) {
      return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${tapConsts}
${REFLECT_FN}
var<workgroup> sh: array<f32, ${shSize}>;

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y;
  let ex = wid.x * 32u + lx;
  let by = wid.y * ${TILE}u;
  let ez = wid.z;
  if (by >= P.ney || ez >= P.nez) { return; }
  let tileH = min(${TILE}u, P.ney - by);
  let validX = ex < P.nex;
  let zBase = ez * P.nex * P.ney;
  let nLoad = tileH + ${2 * R}u;
  for (var ty = ly; ty < nLoad; ty += 8u) {
    var val = 0.0;
    if (validX) {
      let ry = reflectIdx(i32(by) + i32(ty) - ${R}, i32(P.ney));
      val = X[zBase + ry * P.nex + ex];
    }
    sh[ty * 32u + lx] = val;
  }
  workgroupBarrier();
  if (validX) {
    for (var ty = ly; ty < tileH; ty += 8u) {
      let c = (ty + ${R}u) * 32u + lx;
      Y[zBase + (by + ty) * P.nex + ex] = ${blurTapExpr(passes, 'sh', 'c', '32u')};
    }
  }
}`;
    }
    return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
${F16_HELPERS}
${tapConsts}
${REFLECT_FN}
var<workgroup> sh: array<u32, ${shSize}>;

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y;
  let ex = wid.x * 32u + lx;
  let by = wid.y * ${TILE}u;
  let zp = wid.z;
  if (by >= P.ney || zp >= (P.nez >> 1u)) { return; }
  let tileH = min(${TILE}u, P.ney - by);
  let validX = ex < P.nex;
  let zBase = zp * P.nex * P.ney;
  let nLoad = tileH + ${2 * R}u;
  for (var ty = ly; ty < nLoad; ty += 8u) {
    var val = 0u;
    if (validX) {
      let ry = reflectIdx(i32(by) + i32(ty) - ${R}, i32(P.ney));
      val = X[zBase + ry * P.nex + ex];
    }
    sh[ty * 32u + lx] = val;
  }
  workgroupBarrier();
  if (validX) {
    for (var ty = ly; ty < tileH; ty += 8u) {
      let c = (ty + ${R}u) * 32u + lx;
      let out = ${blurTapExprPackedU32(passes, 'sh', 'c', '32u')};
      Y[zBase + (by + ty) * P.nex + ex] = pack2f16v(out, 1.0);
    }
  }
}`;
  }

  const gInvStr = gInvScale.toPrecision(9);
  const dScStr = dScale.toPrecision(9);
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<${f16XY ? 'u32' : 'f32'}>;
@group(0) @binding(2) var<storage, read_write> Y: array<${f16XY ? 'u32' : 'f32'}>;
${fuseScale ? '@group(0) @binding(3) var<storage, read> PHI: array<f32>;' : ''}
${fuseScale && sdsUseHc ? `@group(0) @binding(4) var<storage, read> AE: array<${f16AE ? 'u32' : 'f32'}>;` : ''}
${applyFreeMask ? '@group(0) @binding(3) var<storage, read> FREE: array<u32>;' : ''}
${usePad && !fuseScale ? PAD_UNIFORM : ''}
${fuseScale && sdsUseHc ? helpers : ''}
${fuseScale && sdsUseHc ? aeLoadFnCode(f16AE, aeScale) : ''}
${F16_HELPERS}
${tapConsts}
${REFLECT_FN}
var<workgroup> sh: array<f32, ${shSize}>;

${fuseScale ? `
fn applyScale(vScaled: f32, ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  let v = vScaled * ${gInvStr};
  let idx = ez * sxy + ey * P.nex + ex;
  let ce = PHI[idx];
  let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 0.35);
  var h = ${prw ? '2.0 * P.nun + ' : ''}P.gamn * dw / P.eps + abs(v) / max(P.mv, 1e-4) + 1e-30;
  ${sdsUseHc ? `
  let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
  let fc = loadAE(ex, ey, ez, sxy) * (2.0 * de * de / (e * e * e) - d2e / (e * e));
  h += max(fc, 0.0);
  ` : ''}
  return -v / h;
}
` : ''}

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y;
  let ex = wid.x * 32u + lx;
  let ey = wid.y;
  let bz = wid.z * ${TILE}u;
  if (ey >= P.ney || bz >= P.nez) { return; }
  let tileD = min(${TILE}u, P.nez - bz);
  let validX = ex < P.nex;
  let sxy = P.nex * P.ney;
  let xyOff = ey * P.nex + ex;
  ${applyFreeMask ? 'let freeStride = (P.nex + 31u) >> 5u; let wordX = ex >> 5u; let bitX = ex & 31u;' : ''}
  ${f16XY ? `
  let halfD = tileD >> 1u;
  let zp0 = bz >> 1u;
  for (var tp = ly; tp < halfD; tp += 8u) {
    var vp = vec2f(0.0);
    if (validX) { vp = unpack2x16float(X[(zp0 + tp) * sxy + xyOff]); }
    sh[(${R}u + 2u * tp) * 32u + lx] = vp.x;
    sh[(${R}u + 2u * tp + 1u) * 32u + lx] = vp.y;
  }
  for (var h = ly; h < ${2 * R}u; h += 8u) {
    let tz = select(h, tileD + h, h >= ${R}u);
    var val = 0.0;
    if (validX) {
      let rz = reflectIdx(i32(bz) + i32(tz) - ${R}, i32(P.nez));
      let vp = unpack2x16float(X[(rz >> 1u) * sxy + xyOff]);
      val = select(vp.x, vp.y, (rz & 1u) != 0u);
    }
    sh[tz * 32u + lx] = val;
  }
  workgroupBarrier();
  if (validX) {
    for (var tp = ly; tp < halfD; tp += 8u) {
      let c0 = (2u * tp + ${R}u) * 32u + lx;
      let c1 = c0 + 32u;
      var v0 = ${blurTapExpr(passes, 'sh', 'c0', '32u')};
      var v1 = ${blurTapExpr(passes, 'sh', 'c1', '32u')};
      let ez0 = bz + 2u * tp;
      let ez1 = ez0 + 1u;
      ${fuseScale ? `
      v0 = applyScale(v0, ex, ey, ez0, sxy);
      v1 = applyScale(v1, ex, ey, ez1, sxy);
      Y[(zp0 + tp) * sxy + xyOff] = pack2f16(v0, v1, ${dScStr});
      ` : applyFreeMask ? `
      let f0 = (((FREE[(ez0 * P.ney + ey) * freeStride + wordX] >> bitX) & 1u) != 0u)${usePad ? ' && !inPad(ex, ey, ez0)' : ''};
      let f1 = (((FREE[(ez1 * P.ney + ey) * freeStride + wordX] >> bitX) & 1u) != 0u)${usePad ? ' && !inPad(ex, ey, ez1)' : ''};
      Y[(zp0 + tp) * sxy + xyOff] = pack2f16(select(0.0, v0, f0), select(0.0, v1, f1), 1.0);
      ` : usePad ? `
      let f0 = !inPad(ex, ey, ez0);
      let f1 = !inPad(ex, ey, ez1);
      Y[(zp0 + tp) * sxy + xyOff] = pack2f16(select(0.0, v0, f0), select(0.0, v1, f1), 1.0);
      ` : 'Y[(zp0 + tp) * sxy + xyOff] = pack2f16(v0, v1, 1.0);'}
    }
  }
  ` : `
  let nLoad = tileD + ${2 * R}u;
  for (var tz = ly; tz < nLoad; tz += 8u) {
    var val = 0.0;
    if (validX) {
      let rz = reflectIdx(i32(bz) + i32(tz) - ${R}, i32(P.nez));
      val = X[rz * sxy + xyOff];
    }
    sh[tz * 32u + lx] = val;
  }
  workgroupBarrier();
  if (validX) {
    for (var tz = ly; tz < tileD; tz += 8u) {
      let c = (tz + ${R}u) * 32u + lx;
      let v = ${blurTapExpr(passes, 'sh', 'c', '32u')};
      let ez = bz + tz;
      let idx = ez * sxy + xyOff;
      ${fuseScale ? `
      Y[idx] = applyScale(v, ex, ey, ez, sxy);
      ` : applyFreeMask ? `
      let wFree = FREE[(ez * P.ney + ey) * freeStride + wordX];
      let isFree = (((wFree >> bitX) & 1u) != 0u)${usePad ? ' && !inPad(ex, ey, ez)' : ''};
      Y[idx] = select(0.0, v, isFree);
      ` : usePad ? `
      Y[idx] = select(v, 0.0, inPad(ex, ey, ez));
      ` : 'Y[idx] = v;'}
    }
  }
  `}
}`;
}

// D3. No-CAND On-the-Fly Factored-Delta mmEval (lean: skips AE when d==0, zero extra regs!)
export function mmEvalDeltaShader(designStruct, helpers, {
  bz = 16, f16AE = false, aeScale = 32768.0, f16D = false, dInvScale = 1.0, prw = false,
} = {}) {
  const dInvStr = dInvScale.toPrecision(9);
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<${f16AE ? 'u32' : 'f32'}>;
@group(0) @binding(3) var<storage, read> D: array<${f16D ? 'u32' : 'f32'}>;
@group(0) @binding(4) var<storage, read> S: array<f32>;
@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;
${helpers}
${aeLoadFnCode(f16AE, aeScale)}

var<workgroup> shP: array<f32, 578>;
var<workgroup> shD: array<f32, 578>;
var<workgroup> shRed: array<vec4f, 256>;

fn loadD(tx: u32, ty: u32, ez: u32, sxy: u32) -> f32 {
  ${f16D ? `
  let dp = unpack2x16float(D[(ez >> 1u) * sxy + ty * P.nex + tx]);
  return select(dp.x, dp.y, (ez & 1u) != 0u) * ${dInvStr};
  ` : 'return D[ez * sxy + ty * P.nex + tx];'}
}

fn cand4(p: f32, d: f32, s: vec4f) -> vec4f {
  ${prw
    ? 'return vec4f(p) + clamp(s * d, vec4f(-P.mv), vec4f(P.mv));'
    : 'return clamp(vec4f(p) + clamp(s * d, vec4f(-P.mv), vec4f(P.mv)), vec4f(0.0), vec4f(1.0));'}
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = wid.x * 16u; let by = wid.y * 16u;
  let bz0 = wid.z * ${bz}u; let bz1 = min(bz0 + ${bz}u, P.nez);
  let ex = bx + lx; let ey = by + ly;
  let validXY = (ex < P.nex && ey < P.ney);
  let sxy = P.nex * P.ney;
  let s = vec4f(P.s0, P.s1, P.s2, P.s3) * S[126u];
  let gqHalf = 0.5 * P.gamn * P.eps;
  let gWell = P.gamn / P.eps;

  for (var t = lidx; t < 289u; t += 256u) {
    let tx = bx + (t % 17u); let ty = by + (t / 17u);
    if (tx < P.nex && ty < P.ney && bz0 < P.nez) {
      shP[t] = PHI[bz0 * sxy + ty * P.nex + tx];
      shD[t] = loadD(tx, ty, bz0, sxy);
    } else {
      shP[t] = 0.0; shD[t] = 0.0;
    }
  }
  workgroupBarrier();

  var acc = vec4f(0.0);
  var curSlot = 0u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let ezN = ez + 1u;
    for (var t = lidx; t < 289u; t += 256u) {
      let tx = bx + (t % 17u); let ty = by + (t / 17u);
      if (tx < P.nex && ty < P.ney && ezN < P.nez) {
        shP[nxtOff + t] = PHI[ezN * sxy + ty * P.nex + tx];
        shD[nxtOff + t] = loadD(tx, ty, ezN, sxy);
      } else {
        shP[nxtOff + t] = 0.0; shD[nxtOff + t] = 0.0;
      }
    }
    workgroupBarrier();

    if (validXY) {
      let cIdx = curOff + ly * 17u + lx;
      let p = shP[cIdx];
      let d = shD[cIdx];
      var cv = vec4f(p);
      var dc = vec4f(0.0);
      if (d != 0.0) {
        cv = cand4(p, d, s);
        dc = cv - vec4f(p);
        let a = loadAE(ex, ey, ez, sxy);
        let ep = Ei(p);
        let ec = vec4f(Ei(cv.x), Ei(cv.y), Ei(cv.z), Ei(cv.w));
        let dComp = a * (vec4f(ep) - ec) / (vec4f(ep) * ec);
        let up = p * (1.0 - p);
        let uc = cv * (vec4f(1.0) - cv);
        let dPsi = (dc * (vec4f(1.0) - cv - vec4f(p))) * (uc + vec4f(up));
        acc += dComp + ${prw ? 'P.nun * dc * (cv + vec4f(p))' : 'P.nun * dc'} + gWell * dPsi;
      }
      var dEdge = vec4f(0.0);
      if (ex + 1u < P.nex) {
        let dx = shD[cIdx + 1u];
        if (d != 0.0 || dx != 0.0) {
          let px = shP[cIdx + 1u];
          let cx = cand4(px, dx, s);
          dEdge += (dc - (cx - vec4f(px))) * ((cv - cx) + vec4f(p - px));
        }
      }
      if (ey + 1u < P.ney) {
        let dy = shD[cIdx + 17u];
        if (d != 0.0 || dy != 0.0) {
          let py = shP[cIdx + 17u];
          let cy = cand4(py, dy, s);
          dEdge += (dc - (cy - vec4f(py))) * ((cv - cy) + vec4f(p - py));
        }
      }
      if (ezN < P.nez) {
        let dz = shD[nxtOff + ly * 17u + lx];
        if (d != 0.0 || dz != 0.0) {
          let pz = shP[nxtOff + ly * 17u + lx];
          let cz = cand4(pz, dz, s);
          dEdge += (dc - (cz - vec4f(pz))) * ((cv - cz) + vec4f(p - pz));
        }
      }
      acc += gqHalf * dEdge;
    }
    workgroupBarrier();
    curSlot = nxtSlot;
  }

  shRed[lidx] = acc;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (lidx < st) { shRed[lidx] += shRed[lidx + st]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = shRed[0];
  }
}`;
}

export function mmSelectFinalShader(designStruct) {
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;

var<workgroup> sh: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec4f(0.0);
  for (var i = lid; i < P.p0; i += 256u) { acc += PART[i]; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (lid < st) { sh[lid] += sh[lid + st]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let b = P.sbase;
    let dm = sh[0];
    S[b] = dm.x; S[b + 1u] = dm.y; S[b + 2u] = dm.z; S[b + 3u] = dm.w; S[b + 4u] = 0.0;
    var best = 0.0; var k = -1;
    let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
    if (ok) {
      if (dm.x < best) { best = dm.x; k = 0; }
      if (dm.y < best) { best = dm.y; k = 1; }
      if (dm.z < best) { best = dm.z; k = 2; }
      if (dm.w < best) { best = dm.w; k = 3; }
    }
    S[b + 5u] = f32(k);
    let sc = S[126u];
    var step = 0.0;
    if (k == 0) { step = P.s0 * sc; }
    else if (k == 1) { step = P.s1 * sc; }
    else if (k == 2) { step = P.s2 * sc; }
    else if (k == 3) { step = P.s3 * sc; }
    S[b + 6u] = step;
    if (ok && k == 0) { S[126u] = min(sc * 2.0, P.smax); }
    if (ok && (k == 3 || k < 0)) { S[126u] = max(sc * 0.5, 1e-3); }
    if (ok) {
      if (k >= 0) { S[${SL_FAST.SDS_REJ}u] = 0.0; S[${SL_FAST.SDS_CD}u] = -1.0; }
      else { S[${SL_FAST.SDS_REJ}u] = S[${SL_FAST.SDS_REJ}u] + 1.0; }
    }
  }
}`;
}

// D4. Fused select + relax + E0 = Ei(phi) + optional fused poolE(L0 -> L1)!
export function selectRelaxInterpShader(designStruct, helpers, {
  mode = 'jacobi', useStep = true, writeE = true, fusePoolE1 = false, bz = 16,
  f16AE = false, aeScale = 32768.0, f16D = false, dInvScale = 1.0,
  f16E = false, eScale0 = 16384.0, eScale1 = 8192.0, prw = false, usePad = false,
} = {}) {
  const isJacobi = mode === 'jacobi';
  const isRB1 = mode === 'rb1';
  const rbColor = isRB1 ? 1 : 0;
  const doPool1 = isJacobi && writeE && fusePoolE1;
  const dInvStr = dInvScale.toPrecision(9);
  const eSc0Str = eScale0.toPrecision(9);
  const eSc1Str = eScale1.toPrecision(9);
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, ${isJacobi ? 'read' : 'read_write'}> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<${f16AE ? 'u32' : 'f32'}>;
${useStep ? `@group(0) @binding(3) var<storage, read> D: array<${f16D ? 'u32' : 'f32'}>;` : ''}
@group(0) @binding(4) var<storage, read> S: array<f32>;
${isJacobi ? '@group(0) @binding(5) var<storage, read_write> PHIOUT: array<f32>;' : ''}
${writeE ? `@group(0) @binding(6) var<storage, read_write> E: array<${f16E ? 'u32' : 'f32'}>;` : ''}
${doPool1 ? `@group(0) @binding(7) var<storage, read_write> E1: array<${f16E ? 'u32' : 'f32'}>;` : ''}
${usePad ? PAD_UNIFORM : ''}
${helpers}
${F16_HELPERS}
${aeLoadFnCode(f16AE, aeScale)}

var<workgroup> sh: array<f32, 972>;
${doPool1 ? 'var<workgroup> shPool: array<f32, 256>;' : ''}

fn loadCell(gx: i32, gy: i32, gz: i32, bx: i32, by: i32, bz0: i32, bz1: i32, sxy: u32, step: f32) -> f32 {
  if (gx < 0 || gx >= i32(P.nex) || gy < 0 || gy >= i32(P.ney) || gz < 0 || gz >= i32(P.nez)) {
    return 0.0;
  }
  ${!isJacobi ? `
  let par = (u32(gx) + u32(gy) + u32(gz)) & 1u;
  let inOwn = (gx >= bx && gx < bx + 16 && gy >= by && gy < by + 16 && gz >= bz0 && gz < bz1);
  if (par == ${rbColor}u && !inOwn) { return 0.0; }
  ` : ''}
  let idx = u32(gz) * sxy + u32(gy) * P.nex + u32(gx);
  let p = PHI[idx];
  ${useStep ? `
  if (step != 0.0${isRB1 ? ' && par == 1u' : ''}) {
    ${f16D ? `
    let dp = unpack2x16float(D[(u32(gz) >> 1u) * sxy + u32(gy) * P.nex + u32(gx)]);
    let dv = select(dp.x, dp.y, (u32(gz) & 1u) != 0u) * ${dInvStr};
    ` : 'let dv = D[idx];'}
    return ${prw ? 'p + clamp(step * dv, -P.mv, P.mv)' : 'clamp(p + clamp(step * dv, -P.mv, P.mv), 0.0, 1.0)'};
  }
  ` : ''}
  return p;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${bz}u); let bz1 = min(bz0 + ${bz}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let sxy = P.nex * P.ney;

  let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
  let step = ${useStep ? 'select(0.0, S[P.sbase + 6u], ok)' : '0.0'};
  let gq = P.gamn * P.eps;
  let gWell = P.gamn / P.eps;
  ${writeE && f16E ? 'var eEven = 0.0;' : ''}
  ${doPool1 ? 'let nxc = P.nex >> 1u; let nyc = P.ney >> 1u; let sxyC = nxc * nyc; var poolEven = 0.0; var e1Even = 0.0;' : ''}

  for (var t = lidx; t < 324u; t += 256u) {
    let gx = bx + i32(t % 18u) - 1;
    let gy = by + i32(t / 18u) - 1;
    sh[t] = loadCell(gx, gy, bz0 - 1, bx, by, bz0, bz1, sxy, step);
    sh[324u + t] = loadCell(gx, gy, bz0, bx, by, bz0, bz1, sxy, step);
  }
  workgroupBarrier();

  var prevSlot = 0u; var curSlot = 1u; var nxtSlot = 2u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtOff = nxtSlot * 324u;
    for (var t = lidx; t < 324u; t += 256u) {
      let gx = bx + i32(t % 18u) - 1;
      let gy = by + i32(t / 18u) - 1;
      sh[nxtOff + t] = loadCell(gx, gy, ez + 1, bx, by, bz0, bz1, sxy, step);
    }
    workgroupBarrier();

    ${doPool1 ? 'var eOut = 0.0;' : ''}
    if (validXY) {
      let c = (ly + 1u) * 18u + (lx + 1u);
      let curOff = curSlot * 324u;
      let prevOff = prevSlot * 324u;
      let eIdx = u32(ez) * sxy + u32(ey) * P.nex + u32(ex);
      ${isJacobi ? `
      let ce = sh[curOff + c];
      var xNew = ce;
      if (ok${usePad ? ' && !inPad(u32(ex), u32(ey), u32(ez))' : ''}) {
        var lap = 0.0; var nb = 0.0;
        if (ex > 0) { lap += ce - sh[curOff + c - 1u]; nb += 1.0; }
        if (ex + 1 < i32(P.nex)) { lap += ce - sh[curOff + c + 1u]; nb += 1.0; }
        if (ey > 0) { lap += ce - sh[curOff + c - 18u]; nb += 1.0; }
        if (ey + 1 < i32(P.ney)) { lap += ce - sh[curOff + c + 18u]; nb += 1.0; }
        if (ez > 0) { lap += ce - sh[prevOff + c]; nb += 1.0; }
        if (ez + 1 < i32(P.nez)) { lap += ce - sh[nxtOff + c]; nb += 1.0; }
        let a = loadAE(u32(ex), u32(ey), u32(ez), sxy);
        let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
        ${prw ? `
        let gr = -a * de / (e * e) + 2.0 * P.nun * ce + gWell * dpsi(ce) + gq * lap;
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
          let v = dComp + gWell * dPsi + (2.0 * P.nun * ce + gq * lap) * d + (P.nun + gq * nb) * d * d;
          if (v < bv) { bv = v; best = d; }
          s *= 0.5;
        }
        ` : `
        let gr = -a * de / (e * e) + P.nun + gWell * dpsi(ce) + gq * lap;
        let fc = a * (2.0 * de * de / (e * e * e) - d2e / (e * e));
        let h = max(fc, 0.0) + 2.0 * gWell + 2.0 * gq * nb + 1e-30;
        let st = clamp(-gr / h, -P.mv, P.mv);
        let f0 = a / e + gWell * psi(ce);
        var best = 0.0; var bv = 0.0;
        var s = st;
        for (var k = 0; k < 4; k++) {
          let x = clamp(ce + s, 0.0, 1.0); let d = x - ce;
          let v = a / Ei(x) + gWell * psi(x) - f0 + (P.nun + gq * lap) * d + gq * nb * d * d;
          if (v < bv) { bv = v; best = d; }
          s *= 0.5;
        }
        `}
        xNew = ce + best;
      }
      PHIOUT[eIdx] = xNew;
      ${writeE ? `
      let eNew = Ei(xNew);
      ${doPool1 ? 'eOut = eNew;' : ''}
      ${f16E ? `
      if ((ez & 1) == 0) { eEven = eNew; }
      else { E[(u32(ez) >> 1u) * sxy + u32(ey) * P.nex + u32(ex)] = pack2f16(eEven, eNew, ${eSc0Str}); }
      ` : 'E[eIdx] = eNew;'}
      ` : ''}
      ` : `
      var xCur = sh[curOff + c];
      if (ok && ((u32(ex) + u32(ey) + u32(ez)) & 1u) == ${rbColor}u${usePad ? ' && !inPad(u32(ex), u32(ey), u32(ez))' : ''}) {
        let ce = xCur;
        var lap = 0.0; var nb = 0.0;
        if (ex > 0) { lap += ce - sh[curOff + c - 1u]; nb += 1.0; }
        if (ex + 1 < i32(P.nex)) { lap += ce - sh[curOff + c + 1u]; nb += 1.0; }
        if (ey > 0) { lap += ce - sh[curOff + c - 18u]; nb += 1.0; }
        if (ey + 1 < i32(P.ney)) { lap += ce - sh[curOff + c + 18u]; nb += 1.0; }
        if (ez > 0) { lap += ce - sh[prevOff + c]; nb += 1.0; }
        if (ez + 1 < i32(P.nez)) { lap += ce - sh[nxtOff + c]; nb += 1.0; }
        let a = loadAE(u32(ex), u32(ey), u32(ez), sxy);
        let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
        ${prw ? `
        let gr = -a * de / (e * e) + 2.0 * P.nun * ce + gWell * dpsi(ce) + gq * lap;
        let fc = a * (2.0 * de * de / (e * e * e) - d2e / (e * e));
        let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 2.0);
        let h = max(fc, 0.0) + 2.0 * P.nun + gWell * dw + gq * nb + 1e-30;
        let st = clamp(-gr / h, -P.mv, P.mv);
        var best = 0.0; var bv = 0.0;
        var s = st;
        for (var k = 0; k < 4; k++) {
          let x = ce + s; let d = s;
          let exv = Ei(x);
          let dComp = a * (e - exv) / (e * exv);
          let dPsi = d * (1.0 - x - ce) * (x * (1.0 - x) + ce * (1.0 - ce));
          let v = dComp + gWell * dPsi + (2.0 * P.nun * ce + gq * lap) * d + (P.nun + 0.5 * gq * nb) * d * d;
          if (v < bv) { bv = v; best = d; }
          s *= 0.5;
        }
        ` : `
        let gr = -a * de / (e * e) + P.nun + gWell * dpsi(ce) + gq * lap;
        let fc = a * (2.0 * de * de / (e * e * e) - d2e / (e * e));
        let h = max(fc, 0.0) + 2.0 * gWell + gq * nb + 1e-30;
        let st = clamp(-gr / h, -P.mv, P.mv);
        let f0 = a / e + gWell * psi(ce);
        var best = 0.0; var bv = 0.0;
        var s = st;
        for (var k = 0; k < 4; k++) {
          let x = clamp(ce + s, 0.0, 1.0); let d = x - ce;
          let v = a / Ei(x) + gWell * psi(x) - f0 + (P.nun + gq * lap) * d + 0.5 * gq * nb * d * d;
          if (v < bv) { bv = v; best = d; }
          s *= 0.5;
        }
        `}
        xCur = ce + best;
        PHI[eIdx] = xCur;
        ${writeE && !f16E ? 'E[eIdx] = Ei(xCur);' : ''}
      }
      ${writeE && f16E && isRB1 ? `
      let eCur = Ei(xCur);
      if ((ez & 1) == 0) { eEven = eCur; }
      else { E[(u32(ez) >> 1u) * sxy + u32(ey) * P.nex + u32(ex)] = pack2f16(eEven, eCur, ${eSc0Str}); }
      ` : ''}
      `}
    }
    ${doPool1 ? `
    shPool[lidx] = eOut;
    workgroupBarrier();
    if ((lx & 1u) == 0u && (ly & 1u) == 0u && validXY) {
      let s4 = shPool[lidx] + shPool[lidx + 1u] + shPool[lidx + 16u] + shPool[lidx + 17u];
      if ((ez & 1) == 0) {
        poolEven = s4;
      } else {
        let ec = 0.25 * (poolEven + s4);
        let cx = u32(ex) >> 1u;
        let cy = u32(ey) >> 1u;
        let cz = u32(ez) >> 1u;
        ${f16E ? `
        if ((cz & 1u) == 0u) {
          e1Even = ec;
        } else {
          E1[(cz >> 1u) * sxyC + cy * nxc + cx] = pack2f16(e1Even, ec, ${eSc1Str});
        }
        ` : 'E1[cz * sxyC + cy * nxc + cx] = ec;'}
      }
    }
    ` : ''}
    workgroupBarrier();
    let tmp = prevSlot; prevSlot = curSlot; curSlot = nxtSlot; nxtSlot = tmp;
  }
}`;
}

// D5. Fast 2.5D Tiled Design Objective Reduction
export function dobjFastShader(designStruct, helpers, { bz = 16, prw = false } = {}) {
  return /* wgsl */`
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<vec4f>;
${helpers}

var<workgroup> shP: array<f32, 578>;
var<workgroup> shRed: array<vec4f, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = wid.x * 16u; let by = wid.y * 16u;
  let bz0 = wid.z * ${bz}u; let bz1 = min(bz0 + ${bz}u, P.nez);
  let ex = bx + lx; let ey = by + ly;
  let validXY = (ex < P.nex && ey < P.ney);
  let sxy = P.nex * P.ney;

  for (var t = lidx; t < 289u; t += 256u) {
    let tx = bx + (t % 17u); let ty = by + (t / 17u);
    shP[t] = select(0.0, PHI[bz0 * sxy + ty * P.nex + tx], tx < P.nex && ty < P.ney && bz0 < P.nez);
  }
  workgroupBarrier();

  var acc = vec4f(0.0);
  var curSlot = 0u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let ezN = ez + 1u;
    for (var t = lidx; t < 289u; t += 256u) {
      let tx = bx + (t % 17u); let ty = by + (t / 17u);
      shP[nxtOff + t] = select(0.0, PHI[ezN * sxy + ty * P.nex + tx], tx < P.nex && ty < P.ney && ezN < P.nez);
    }
    workgroupBarrier();
    if (validXY) {
      let c = curOff + ly * 17u + lx;
      let ce = shP[c];
      var edge = 0.0;
      if (ex + 1u < P.nex) { let d = ce - shP[c + 1u]; edge += d * d; }
      if (ey + 1u < P.ney) { let d = ce - shP[c + 17u]; edge += d * d; }
      if (ezN < P.nez) { let d = ce - shP[nxtOff + ly * 17u + lx]; edge += d * d; }
      ${prw
        ? 'let ce2 = ce * ce; acc += vec4f(P.nun * ce2, P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps), ce2, ce);'
        : 'acc += vec4f(P.nun * ce, P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps), ce, 0.0);'}
    }
    workgroupBarrier();
    curSlot = nxtSlot;
  }

  shRed[lidx] = acc;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (lidx < st) { shRed[lidx] += shRed[lidx + st]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = shRed[0];
  }
}`;
}

// D6. Safe In-Place SoA AXPY for Adaptive 2nd State Step
export function soaAxpyShader({ f16X = false, scXSlot = SL_FAST.SC_Z_CUR } = {}) {
  if (!f16X) {
    return /* wgsl */`
struct U { n: u32, sNum: u32, sDen: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let num = S[P.sNum];
  let den = S[P.sDen];
  var alpha = 0.0;
  if (den > 0.0 && num > 0.0) {
    let k = num / den;
    if (abs(k) < 3.0e38) { alpha = k; }
  }
  if (alpha == 0.0) { return; }
  let stride = nw.x * 256u;
  for (var i = wid.x * 256u + lid; i < P.n; i += stride) {
    Y[i] += alpha * X[i];
  }
}`;
  }
  return /* wgsl */`
struct U { nny: u32, nnz: u32, stride: u32, nPlane: u32, sNum: u32, sDen: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let num = S[P.sNum];
  let den = S[P.sDen];
  var alpha = 0.0;
  if (den > 0.0 && num > 0.0) {
    let k = num / den;
    if (abs(k) < 3.0e38) { alpha = k; }
  }
  if (alpha == 0.0) { return; }
  let invScX = 1.0 / max(S[${scXSlot}u], 1e-30);
  let aSc = alpha * invScX;
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let step = nw.x * 256u;
  for (var i = wid.x * 256u + lid; i < nTotP; i += step) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;
    let xv = unpack2x16float(X[i]);
    Y[fIdx0] += aSc * xv.x;
    if (z0 + 1u < P.nnz) { Y[fIdx0 + sliceXY] += aSc * xv.y; }
  }
}`;
}

// D7. GPU Indirect-Dispatch Control Shaders
export function stateControlShader() {
  return /* wgsl */`
struct CtrlU { nSlots: u32, gslot: u32, ffslot: u32, gmax: f32 };
@group(0) @binding(0) var<uniform> P: CtrlU;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> TBL: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> IND: array<vec4u>;

var<workgroup> wRun: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid == 0u) {
    let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
    wRun = select(1u, 0u, ok);
    S[${SL_FAST.STATE2_RAN}u] = f32(wRun);
  }
  workgroupBarrier();
  let run = (wRun != 0u);
  for (var i = lid; i < P.nSlots; i += 64u) {
    let e = TBL[i];
    if (e.w == ${IND_GROUP.STATE2}u) {
      IND[i] = select(vec4u(0u), vec4u(e.xyz, 0u), run);
    }
  }
}`;
}

export function designControlShader() {
  return /* wgsl */`
struct CtrlU {
  nSlots: u32, gslot: u32, ffslot: u32, gmax: f32,
  mmInner: u32, mmBase: u32, sdsSkipAfter: u32, sdsRetryEvery: u32,
  gateSkip: u32, fuseDobj: u32, p0: u32, p1: u32,
};
@group(0) @binding(0) var<uniform> P: CtrlU;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> TBL: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> IND: array<vec4u>;

var<workgroup> wMask: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid == 0u) {
    let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
    let dirty = S[${SL_FAST.DOBJ_DIRTY}u] > 0.5;
    let runDes = ok || (P.gateSkip == 0u);
    let runHier = ok || (P.gateSkip == 0u);
    var runSds = runDes;
    if (ok && P.sdsSkipAfter > 0u && S[${SL_FAST.SDS_REJ}u] >= f32(P.sdsSkipAfter)) {
      let cd = S[${SL_FAST.SDS_CD}u];
      if (cd < -0.5) {
        runSds = false;
        S[${SL_FAST.SDS_CD}u] = f32(P.sdsRetryEvery) - 1.0;
      } else if (cd > 0.5) {
        runSds = false;
        S[${SL_FAST.SDS_CD}u] = cd - 1.0;
      } else {
        runSds = true;
        S[${SL_FAST.SDS_CD}u] = -1.0;
      }
    }
    var runDobj = false;
    if (P.fuseDobj != 0u) {
      if (ok) {
        runDobj = !runSds;
        S[${SL_FAST.DOBJ_DIRTY}u] = 1.0;
      } else {
        runDobj = dirty && !runSds;
        S[${SL_FAST.DOBJ_DIRTY}u] = 0.0;
      }
    }
    S[${SL_FAST.SDS_RAN}u] = select(0.0, 1.0, ok && runSds);
    if (!ok || !runSds) {
      for (var t = 0u; t < P.mmInner; t++) {
        S[P.mmBase + 8u * t + 5u] = -1.0;
        S[P.mmBase + 8u * t + 6u] = 0.0;
      }
    }
    var m = 0u;
    if (runSds)  { m |= (1u << ${IND_GROUP.SDS}u); }
    if (runDes)  { m |= (1u << ${IND_GROUP.DESIGN}u); }
    if (runDobj) { m |= (1u << ${IND_GROUP.DOBJ}u); }
    if (runHier) { m |= (1u << ${IND_GROUP.HIER}u); }
    wMask = m;
  }
  workgroupBarrier();
  let mask = wMask;
  for (var i = lid; i < P.nSlots; i += 64u) {
    let e = TBL[i];
    if (e.w != ${IND_GROUP.STATE2}u) {
      let en = ((mask >> e.w) & 1u) != 0u;
      IND[i] = select(vec4u(0u), vec4u(e.xyz, 0u), en);
    }
  }
}`;
}
