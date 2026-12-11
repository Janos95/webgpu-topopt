// Solver kernel family 'jac0'. Flags: F16_B, F16_Y, LSKIP (as in bjac.wgsl: a workgroup without an active node whose
// zeros Y already holds does nothing; P.p2, P.p3: workgroups along x and y).
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32, nnyC: u32, strideC: u32, nPlaneC: u32,
  omega0: f32, nnzC: u32, p2: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
#if !F16_B
@group(0) @binding(1) var<storage, read> B: array<f32>;
#else
@group(0) @binding(1) var<storage, read> B: array<u32>;
#endif
@group(0) @binding(2) var<storage, read> E: array<u32>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;
#if !F16_Y
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
#else
@group(0) @binding(4) var<storage, read_write> Y: array<u32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;
#endif
#if LSKIP
@group(0) @binding(6) var<storage, read> LFLAGS: array<u32>;
#endif
#include "solver/inc/f16.wgsl"
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
const E_INV_SC: f32 = ${E_INV_SCALE};

fn ldE(ex: i32, ey: i32, ez: i32) -> f32 {
  if (ex < 0 || ex >= i32(P.nex) || ey < 0 || ey >= i32(P.ney) || ez < 0 || ez >= i32(P.nez)) { return 0.0; }
  let pair = unpack2x16float(E[((u32(ez) >> 1u) * P.ney + u32(ey)) * P.nex + u32(ex)]);
  return select(pair.x, pair.y, (u32(ez) & 1u) != 0u) * E_INV_SC;
}

fn ldEPair(ex: i32, ey: i32, ezEven: i32) -> vec2f {
  if (ex < 0 || ex >= i32(P.nex) || ey < 0 || ey >= i32(P.ney) || ezEven < 0 || ezEven >= i32(P.nez)) { return vec2f(0.0); }
  return unpack2x16float(E[((u32(ezEven) >> 1u) * P.ney + u32(ey)) * P.nex + u32(ex)]) * E_INV_SC;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
#if LSKIP
  if (LFLAGS[(wid.z * P.p3 + wid.y) * P.p2 + wid.x] == 0u) { return; }
#endif
  let ix = i32(wid.x * 16u + lid.x);
  let iy = i32(wid.y * 16u + lid.y);
#if !F16_Y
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
#else
  let zp = wid.z;
  let iz0 = i32(zp * 2u);
  if (ix >= i32(P.nnx) || iy >= i32(P.nny) || iz0 >= i32(P.nnz)) { return; }
  let has1 = (iz0 + 1 < i32(P.nnz));
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
#endif
#if F16_B
  let invScB = 1.0 / max(S[168u] * ${B_SCALE_MUL}, 1e-30);
#endif
#if F16_Y
  let scY = S[169u];
  let pidx = (zp * P.nny + u32(iy)) * P.stride + u32(ix);
#endif
#if !F16_B && F16_Y
  let idx0 = (u32(iz0) * P.nny + u32(iy)) * P.stride + u32(ix);
  let b0 = vec3f(B[idx0], B[idx0 + P.nPlane], B[idx0 + 2u * P.nPlane]);
  var b1 = vec3f(0.0);
  if (has1) {
    let idx1 = idx0 + P.nny * P.stride;
    b1 = vec3f(B[idx1], B[idx1 + P.nPlane], B[idx1 + 2u * P.nPlane]);
  }
#endif
#if F16_B
  let bxP = unpack2x16float(B[pidx]) * invScB;
  let byP = unpack2x16float(B[pidx + nPlaneP]) * invScB;
  let bzP = unpack2x16float(B[pidx + 2u * nPlaneP]) * invScB;
  let b0 = vec3f(bxP.x, byP.x, bzP.x);
  let b1 = vec3f(bxP.y, byP.y, bzP.y);
#endif
#if F16_Y
  let em0 = ldE(ix, iy, iz0 - 1); let em1 = ldE(ix - 1, iy, iz0 - 1);
  let em2 = ldE(ix, iy - 1, iz0 - 1); let em3 = ldE(ix - 1, iy - 1, iz0 - 1);
  let ep0 = ldEPair(ix, iy, iz0); let ep1 = ldEPair(ix - 1, iy, iz0);
  let ep2 = ldEPair(ix, iy - 1, iz0); let ep3 = ldEPair(ix - 1, iy - 1, iz0);
  let e00 = ep0.x; let e01 = ep1.x; let e02 = ep2.x; let e03 = ep3.x;
  let e10 = ep0.y; let e11 = ep1.y; let e12 = ep2.y; let e13 = ep3.y;
  let m0 = nodeMask(&MASK, u32(ix), u32(iy), u32(iz0), P.nnx, P.nny);
  let z0 = P.omega * solveBlock3x3(e00, e01, e02, e03, em0, em1, em2, em3, b0, m0);
  var z1 = vec3f(0.0);
  if (has1) {
    let m1 = nodeMask(&MASK, u32(ix), u32(iy), u32(iz0 + 1), P.nnx, P.nny);
    z1 = P.omega * solveBlock3x3(e10, e11, e12, e13, e00, e01, e02, e03, b1, m1);
  }
  Y[pidx] = pack2f16(z0.x, z1.x, scY);
  Y[pidx + nPlaneP] = pack2f16(z0.y, z1.y, scY);
  Y[pidx + 2u * nPlaneP] = pack2f16(z0.z, z1.z, scY);
#endif
}
