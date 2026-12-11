// Solver kernel 'bjac_X_P_D_f10111'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32, nnyC: u32, strideC: u32, nPlaneC: u32,
  omega0: f32, nnzC: u32, p2: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
@group(0) @binding(5) var<storage, read_write> Y: array<u32>;
@group(0) @binding(6) var<storage, read> XC: array<u32>;
@group(0) @binding(7) var<storage, read_write> PART: array<vec4f>;
@group(0) @binding(8) var<storage, read> S: array<f32>;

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



fn loadXRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let pidx = ((u32(iz) >> 1u) * P.nny + u32(iy)) * P.stride + u32(ix);
  let px = unpack2x16float(X[pidx]);
  let py = unpack2x16float(X[pidx + nPlaneP]);
  let pz = unpack2x16float(X[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
}


fn loadBRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(B[idx], B[idx + P.nPlane], B[idx + 2u * P.nPlane]);
}


var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
var<workgroup> sh1x: array<f32, 256>;
var<workgroup> sh1y: array<f32, 256>;
var<workgroup> sh1z: array<f32, 256>;
var<workgroup> sh2x: array<f32, 256>;
var<workgroup> sh2y: array<f32, 256>;
var<workgroup> sh2z: array<f32, 256>;
var<workgroup> shE: array<vec2f, 256>;


fn loadC(ix: u32, iy: u32, iz: u32, nPlaneCP: u32, invScC: f32) -> vec3f {

  let pidx = ((iz >> 1u) * P.nnyC + iy) * P.strideC + ix;
  let px = unpack2x16float(XC[pidx]);
  let py = unpack2x16float(XC[pidx + nPlaneCP]);
  let pz = unpack2x16float(XC[pidx + 2u * nPlaneCP]);
  let odd = (iz & 1u) != 0u;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invScC;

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



fn loadNode(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invScX: f32, ic0: u32, jc0: u32, oz: u32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
  var v = loadXRaw(ix, iy, iz, nPlaneP, invScX);
  v += prolongFromSh(u32(ix), u32(iy), ic0, jc0, oz);
  return v * m;
}


@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 15u); let by = i32(wid.y * 15u);
  let bz0 = i32(wid.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nnz));
  let ex = bx - 1 + i32(lx); let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nex) && ey >= 0 && ey < i32(P.ney));
  let eXY = u32(max(ey, 0)) * P.nex + u32(max(ex, 0));
  let eSlice = P.nex * P.ney;

  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);

  let nnxC = (P.nex >> 1u) + 1u;
  let ic0 = u32(max(bx - 1, 0)) >> 1u;
  let jc0 = u32(max(by - 1, 0)) >> 1u;
  let ciL = lidx % 10u; let cjL = lidx / 10u;
  let icL = ic0 + ciL; let jcL = jc0 + cjL;
  let validCL = (lidx < 100u && icL < nnxC && jcL < P.nnyC);



  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
  let nPlaneCP = P.strideC * P.nnyC * ((P.nnzC + 1u) >> 1u);
  let invScX = 1.0 / max(S[169u], 1e-30);

  let scY = S[169u];
  let invScC = 1.0 / max(S[169u], 1e-30);


  // Preload 10x10 coarse tile for bz0 - 1 (odd!)
  if (lidx < 100u) {
    var c0 = vec3f(0.0); var c1 = vec3f(0.0);
    if (bz0 - 1 >= 0 && validCL) {
      let K0 = u32(bz0 - 1) >> 1u;
      if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0, nPlaneCP, invScC); }
      if (K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u, nPlaneCP, invScC); }
    }
    sh1x[lidx] = c0.x; sh1y[lidx] = c0.y; sh1z[lidx] = c0.z;
    sh2x[lidx] = c1.x; sh2y[lidx] = c1.y; sh2z[lidx] = c1.z;
  }


  workgroupBarrier();



  {
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1, nPlaneP, invScX, ic0, jc0, 1u);
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1, nPlaneP, invScX, ic0, jc0, 1u);
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }

  workgroupBarrier();

  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
  var prevE = 0.0;
  var curSlot = 0u;
  var yEven = vec3f(0.0);
  var accRZ = 0.0; var accRR = 0.0; var maxR = 0.0; var maxZ = 0.0;

  for (var ez = bz0 - 1; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let zLoad = ez + 1;

    let ozL = u32(zLoad) & 1u;
    if (lidx < 100u) {
      var c0 = vec3f(0.0); var c1 = vec3f(0.0);
      if (zLoad >= 0 && zLoad < i32(P.nnz) && validCL) {
        let K0 = u32(zLoad) >> 1u;
        if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0, nPlaneCP, invScC); }
        if (ozL != 0u && K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u, nPlaneCP, invScC); }
      }
      sh1x[lidx] = c0.x; sh1y[lidx] = c0.y; sh1z[lidx] = c0.z;
      if (ozL != 0u) { sh2x[lidx] = c1.x; sh2y[lidx] = c1.y; sh2z[lidx] = c1.z; }
    }


    workgroupBarrier();


    {
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad, nPlaneP, invScX, ic0, jc0, ozL);
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad, nPlaneP, invScX, ic0, jc0, ozL);
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }

    workgroupBarrier();

    var f0 = vec3f(0.0); var f1 = vec3f(0.0); var f2 = vec3f(0.0); var f3 = vec3f(0.0);
    var nf4 = vec3f(0.0); var nf5 = vec3f(0.0); var nf6 = vec3f(0.0); var nf7 = vec3f(0.0);
    var curE = 0.0;

    if (validXY && ez >= 0 && ez < i32(P.nez)) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;

      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      curE = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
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
      shE[lidx] = vec2f(curE, prevE);
      workgroupBarrier();

      var rowBot = p0; var rowTop = p2;
      var e15 = vec2f(0.0);
      if (lx >= 1u) {
        let lm = lidx - 1u;
        rowBot += vec3f(sh1x[lm], sh1y[lm], sh1z[lm]);
        rowTop += vec3f(sh2x[lm], sh2y[lm], sh2z[lm]);
        e15 = shE[lm];
      }
      workgroupBarrier();

      sh1x[lidx] = rowTop.x; sh1y[lidx] = rowTop.y; sh1z[lidx] = rowTop.z;
      shE[lidx] = vec2f(curE, e15.x); sh2x[lidx] = prevE; sh2y[lidx] = e15.y;
      workgroupBarrier();

      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u); let oy = by + i32(ly - 1u);
        if (ox < i32(P.nnx) && oy < i32(P.nny)) {
          let ym = lidx - 16u;
          let a = rowBot + vec3f(sh1x[ym], sh1y[ym], sh1z[ym]);

          let e23 = shE[ym];
          let e0 = curE; let e1 = e15.x; let e2 = e23.x; let e3 = e23.y;
          let e4 = prevE; let e5 = e15.y; let e6 = sh2x[ym]; let e7 = sh2y[ym];

          let si = curOff + ly * 17u + lx; let u_self = vec3f(suX[si], suY[si], suZ[si]);
          let m = nodeMask(&MASK, u32(ox), u32(oy), u32(ez), P.nnx, P.nny);
          let b_val = loadBRaw(ox, oy, ez) * m;
          let delta = P.omega * solveBlock3x3(e0, e1, e2, e3, e4, e5, e6, e7, b_val - a, m);
          let u_new = (u_self + delta) * m;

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


          accRZ += dot(b_val, u_new);
          accRR += dot(b_val, b_val);
          let ar = abs(b_val);
          maxR = max(maxR, max(ar.x, max(ar.y, ar.z)));
          let az = abs(u_new);
          maxZ = max(maxZ, max(az.x, max(az.y, az.z)));

        }
      }
    }
    workgroupBarrier();
    pf4 = nf4; pf5 = nf5; pf6 = nf6; pf7 = nf7;
    prevE = curE;
    curSlot = nxtSlot;

  }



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

}
