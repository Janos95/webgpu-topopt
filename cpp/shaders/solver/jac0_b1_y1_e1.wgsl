// Solver kernel 'jac0_b1_y1_e1'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32, nnyC: u32, strideC: u32, nPlaneC: u32,
  omega0: f32, nnzC: u32, p2: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
@group(0) @binding(1) var<storage, read> B: array<u32>;
@group(0) @binding(2) var<storage, read> E: array<u32>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<u32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;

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


const K_LAM16: f32 = ${K_LAM16};
const K_2MU16: f32 = ${K_2MU16};
const K_MU16:  f32 = ${K_MU16};
const K_B1:    f32 = ${K_B1};
const K_B2:    f32 = ${K_B2};
const K_S2:    f32 = ${K_S2};
const K_XYZ:   f32 = ${K_XYZ};
const D0_BLK:  f32 = ${D0_BLK};
const C0_BLK:  f32 = ${C0_BLK};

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
  let ix = i32(wid.x * 16u + lid.x);
  let iy = i32(wid.y * 16u + lid.y);

  let zp = wid.z;
  let iz0 = i32(zp * 2u);
  if (ix >= i32(P.nnx) || iy >= i32(P.nny) || iz0 >= i32(P.nnz)) { return; }
  let has1 = (iz0 + 1 < i32(P.nnz));
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
  let invScB = 1.0 / max(S[168u] * ${B_SCALE_MUL}, 1e-30);
  let scY = S[169u];
  let pidx = (zp * P.nny + u32(iy)) * P.stride + u32(ix);

  let bxP = unpack2x16float(B[pidx]) * invScB;
  let byP = unpack2x16float(B[pidx + nPlaneP]) * invScB;
  let bzP = unpack2x16float(B[pidx + 2u * nPlaneP]) * invScB;
  let b0 = vec3f(bxP.x, byP.x, bzP.x);
  let b1 = vec3f(bxP.y, byP.y, bzP.y);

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


}
