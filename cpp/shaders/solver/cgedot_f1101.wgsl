// Solver kernel 'cgedot_f1101'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct CgEnergyU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: CgEnergyU;
@group(0) @binding(1) var<storage, read> Z: array<u32>;
@group(0) @binding(2) var<storage, read> PIN: array<u32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read> E: array<u32>;
@group(0) @binding(5) var<storage, read> MASK: array<u32>;
@group(0) @binding(6) var<storage, read> S: array<f32>;
@group(0) @binding(7) var<storage, read_write> POUT: array<u32>;
@group(0) @binding(8) var<storage, read_write> PART: array<vec4f>;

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


fn loadZRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let pidx = ((u32(iz) >> 1u) * P.nny + u32(iy)) * P.stride + u32(ix);
  let px = unpack2x16float(Z[pidx]);
  let py = unpack2x16float(Z[pidx + nPlaneP]);
  let pz = unpack2x16float(Z[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
}


fn loadPinRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let pidx = ((u32(iz) >> 1u) * P.nny + u32(iy)) * P.stride + u32(ix);
  let px = unpack2x16float(PIN[pidx]);
  let py = unpack2x16float(PIN[pidx + nPlaneP]);
  let pz = unpack2x16float(PIN[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
}


fn loadRRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(R[idx], R[idx + P.nPlane], R[idx + 2u * P.nPlane]);
}


var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nez));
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

  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
  let invScZ = 1.0 / max(S[169u], 1e-30);
  let invScPin = 1.0 / max(S[170u], 1e-30); let scPout = S[169u];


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
      pv = loadZRaw(nx, ny, bz0, nPlaneP, invScZ);
      if (hasBeta) { pv += beta * loadPinRaw(nx, ny, bz0, nPlaneP, invScPin); }
      pv *= m;
      let own = (tx < 16 || nx == i32(P.nex)) && (ty < 16 || ny == i32(P.ney));
      if (own) {
        if (hasBeta) { accPR += dot(pv, loadRRaw(nx, ny, bz0)); }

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
        pv = loadZRaw(nx, ny, zLoad, nPlaneP, invScZ);
        if (hasBeta) { pv += beta * loadPinRaw(nx, ny, zLoad, nPlaneP, invScPin); }
        pv *= m;
        let own = ownZ && (tx < 16 || nx == i32(P.nex)) && (ty < 16 || ny == i32(P.ney));
        if (own) {
          if (hasBeta) { accPR += dot(pv, loadRRaw(nx, ny, zLoad)); }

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

      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      accPKP += select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE} * se;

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
}
