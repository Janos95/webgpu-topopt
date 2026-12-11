// Solver kernel 'resrest_X_f1111'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct RestrictU {
  nexF: u32, neyF: u32, nezF: u32, nnxF: u32,
  nnyF: u32, nnzF: u32, strideF: u32, nPlaneF: u32,
  nnxC: u32, nnyC: u32, nnzC: u32, strideC: u32,
  nPlaneC: u32, omega0: f32, p1: u32, p2: u32,
};
@group(0) @binding(0) var<uniform> P: RestrictU;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<u32>;
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASKF: array<u32>;
@group(0) @binding(5) var<storage, read> MASKC: array<u32>;
@group(0) @binding(6) var<storage, read_write> BC: array<u32>;
@group(0) @binding(7) var<storage, read> S: array<f32>;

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
  if (ix < 0 || ix >= i32(P.nnxF) || iy < 0 || iy >= i32(P.nnyF) || iz < 0 || iz >= i32(P.nnzF)) { return vec3f(0.0); }
  let pidx = ((u32(iz) >> 1u) * P.nnyF + u32(iy)) * P.strideF + u32(ix);
  let px = unpack2x16float(X[pidx]);
  let py = unpack2x16float(X[pidx + nPlaneP]);
  let pz = unpack2x16float(X[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
}


fn loadBRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnxF) || iy < 0 || iy >= i32(P.nnyF) || iz < 0 || iz >= i32(P.nnzF)) { return vec3f(0.0); }
  let pidx = ((u32(iz) >> 1u) * P.nnyF + u32(iy)) * P.strideF + u32(ix);
  let px = unpack2x16float(B[pidx]);
  let py = unpack2x16float(B[pidx + nPlaneP]);
  let pz = unpack2x16float(B[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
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
var<workgroup> sh3x: array<f32, 256>;
var<workgroup> sh3y: array<f32, 256>;
var<workgroup> sh3z: array<f32, 256>;


fn loadNode(ix: i32, iy: i32, iz: i32, nPlaneFP: u32, invScX: f32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnxF) || iy < 0 || iy >= i32(P.nnyF) || iz < 0 || iz >= i32(P.nnzF)) { return vec3f(0.0); }
  let m = nodeMask(&MASKF, u32(ix), u32(iy), u32(iz), P.nnxF, P.nnyF);
  return loadXRaw(ix, iy, iz, nPlaneFP, invScX) * m;
}


@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let cx0 = i32(wid.x * 7u);
  let cy0 = i32(wid.y * 7u);
  let cz0 = i32(wid.z * ${BZC_U});
  let cz1 = min(cz0 + ${BZC}, i32(P.nnzC));
  let bx = 2 * cx0 - 1;
  let by = 2 * cy0 - 1;
  let ex = bx - 1 + i32(lx);
  let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nexF) && ey >= 0 && ey < i32(P.neyF));
  let eXY = u32(max(ey, 0)) * P.nexF + u32(max(ex, 0));
  let eSlice = P.nexF * P.neyF;

  let zStart = 2 * cz0 - 2;
  let zEnd = 2 * cz1 - 1;

  let nPlaneFP = P.strideF * P.nnyF * ((P.nnzF + 1u) >> 1u);
  let nPlaneCP = P.strideC * P.nnyC * ((P.nnzC + 1u) >> 1u);
  let invScX = 1.0 / max(S[169u], 1e-30);
  let invScB = 1.0 / max(S[168u] * ${B_SCALE_MUL}, 1e-30);
  let scBC = S[168u] * ${B_SCALE_MUL_COARSE};

  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);



  {
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zStart, nPlaneFP, invScX);
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zStart, nPlaneFP, invScX);
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }

  workgroupBarrier();

  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
  var curSlot = 0u;
  var accCur = vec3f(0.0);
  var bcEven = vec3f(0.0);
  let ci = lidx % 7u;
  let cj = lidx / 7u;

  for (var ez = zStart; ez <= zEnd; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let zLoad = ez + 1;


    {
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad, nPlaneFP, invScX);
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad, nPlaneFP, invScX);
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }

    workgroupBarrier();

    var f0 = vec3f(0.0); var f1 = vec3f(0.0); var f2 = vec3f(0.0); var f3 = vec3f(0.0);
    var nf4 = vec3f(0.0); var nf5 = vec3f(0.0); var nf6 = vec3f(0.0); var nf7 = vec3f(0.0);
    if (validXY && ez >= 0 && ez < i32(P.nezF)) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;

      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      let Ee = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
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

      sh3x[lidx] = rowTop.x; sh3y[lidx] = rowTop.y; sh3z[lidx] = rowTop.z;
      workgroupBarrier();


      var rf = vec3f(0.0);
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u);
        let oy = by + i32(ly - 1u);
        if (ox >= 0 && ox < i32(P.nnxF) && oy >= 0 && oy < i32(P.nnyF) && ez >= 0 && ez < i32(P.nnzF)) {
          let ym = lidx - 16u;
          let a = rowBot + vec3f(sh3x[ym], sh3y[ym], sh3z[ym]);
          let m = nodeMask(&MASKF, u32(ox), u32(oy), u32(ez), P.nnxF, P.nnyF);
          rf = (loadBRaw(ox, oy, ez, nPlaneFP, invScB) - a) * m;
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

  }
}
