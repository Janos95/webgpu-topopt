// Solver kernel family 'bjac'. Flags: PROLONG, DOT, F16_X, F16_B, F16_Y, F16_XC, SPARSE, LSKIP.
// LSKIP (level 1 of the sparse state step, whose mask holds every node outside the active set): a tile without an
// active node gets zeros, and once the buffers of the level hold them (LFLAGS = 0, see tilemark.wgsl) its workgroup
// does nothing. (P.p2, P.p3: tiles along x and y.)
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct SmoothU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega: f32, nnyC: u32, strideC: u32, nPlaneC: u32,
  omega0: f32, nnzC: u32, p2: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: SmoothU;
#if !F16_X
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
#else
@group(0) @binding(1) var<storage, read> X: array<u32>;
#endif
#if F16_B
@group(0) @binding(2) var<storage, read> B: array<u32>;
#endif
#if DOT && F16_X
@group(0) @binding(2) var<storage, read> B: array<f32>;
#endif
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
#if LSKIP
@group(0) @binding(9) var<storage, read> LFLAGS: array<u32>;
#endif
#if !F16_X
@group(0) @binding(5) var<storage, read_write> Y: array<f32>;
#else
@group(0) @binding(5) var<storage, read_write> Y: array<u32>;
#endif
#if F16_B && !PROLONG
@group(0) @binding(8) var<storage, read> S: array<f32>;
#endif
#if !F16_XC && PROLONG
@group(0) @binding(6) var<storage, read> XC: array<f32>;
#endif
#if F16_XC
@group(0) @binding(6) var<storage, read> XC: array<u32>;
#endif
#if F16_B && PROLONG
@group(0) @binding(8) var<storage, read> S: array<f32>;
#endif
#if DOT
@group(0) @binding(7) var<storage, read_write> PART: array<vec4f>;
#endif
#if DOT && F16_X
@group(0) @binding(8) var<storage, read> S: array<f32>;
#endif
#if SPARSE
@group(0) @binding(11) var TILES: texture_2d<u32>;
#endif
#include "solver/inc/f16.wgsl"
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
#if !F16_X
fn loadXRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
#else

fn loadXRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
#if !F16_X
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(X[idx], X[idx + P.nPlane], X[idx + 2u * P.nPlane]);
#else
  let pidx = ((u32(iz) >> 1u) * P.nny + u32(iy)) * P.stride + u32(ix);
  let px = unpack2x16float(X[pidx]);
  let py = unpack2x16float(X[pidx + nPlaneP]);
  let pz = unpack2x16float(X[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
#endif
}
#if !F16_B
fn loadBRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
#else

fn loadBRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
#if !F16_B
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(B[idx], B[idx + P.nPlane], B[idx + 2u * P.nPlane]);
#else
  let pidx = ((u32(iz) >> 1u) * P.nny + u32(iy)) * P.stride + u32(ix);
  let px = unpack2x16float(B[pidx]);
  let py = unpack2x16float(B[pidx + nPlaneP]);
  let pz = unpack2x16float(B[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
#endif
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
#if !F16_B && !PROLONG
fn loadNode(ix: i32, iy: i32, iz: i32) -> vec3f {
#endif
#if F16_B && !PROLONG
fn loadNode(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invScX: f32) -> vec3f {
#endif
#if !F16_XC && PROLONG
fn loadC(ix: u32, iy: u32, iz: u32) -> vec3f {
  let idx = (iz * P.nnyC + iy) * P.strideC + ix;
  return vec3f(XC[idx], XC[idx + P.nPlaneC], XC[idx + 2u * P.nPlaneC]);
#endif
#if F16_XC
fn loadC(ix: u32, iy: u32, iz: u32, nPlaneCP: u32, invScC: f32) -> vec3f {
  let pidx = ((iz >> 1u) * P.nnyC + iy) * P.strideC + ix;
  let px = unpack2x16float(XC[pidx]);
  let py = unpack2x16float(XC[pidx + nPlaneCP]);
  let pz = unpack2x16float(XC[pidx + 2u * nPlaneCP]);
  let odd = (iz & 1u) != 0u;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invScC;
#endif
#if PROLONG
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
#endif
#if !F16_X && PROLONG
fn loadNode(ix: i32, iy: i32, iz: i32, ic0: u32, jc0: u32, oz: u32) -> vec3f {
#endif
#if F16_X && PROLONG
fn loadNode(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invScX: f32, ic0: u32, jc0: u32, oz: u32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
#if !F16_X
  var v = loadXRaw(ix, iy, iz);
#else
  var v = loadXRaw(ix, iy, iz, nPlaneP, invScX);
#endif
#if PROLONG
  v += prolongFromSh(u32(ix), u32(iy), ic0, jc0, oz);
#endif
  return v * m;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
#if LSKIP
  if (LFLAGS[(tw.z * P.p3 + tw.y) * P.p2 + tw.x] == 0u) { return; }
#endif
  let bx = i32(tw.x * 15u); let by = i32(tw.y * 15u);
#if !F16_B || F16_XC || !PROLONG
  let bz0 = i32(tw.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nnz));
#else
  let bz0 = i32(tw.z * 4u); let bz1 = min(bz0 + 4, i32(P.nnz));
#endif
  let ex = bx - 1 + i32(lx); let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nex) && ey >= 0 && ey < i32(P.ney));
  let eXY = u32(max(ey, 0)) * P.nex + u32(max(ex, 0));
  let eSlice = P.nex * P.ney;
  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);
#if F16_B && !PROLONG
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
  let invScX = 1.0 / max(S[169u], 1e-30);
  let invScB = 1.0 / max(S[168u] * ${B_SCALE_MUL}, 1e-30);
  let scY = S[169u];
#endif
#if PROLONG
  let nnxC = (P.nex >> 1u) + 1u;
  let ic0 = u32(max(bx - 1, 0)) >> 1u;
  let jc0 = u32(max(by - 1, 0)) >> 1u;
  let ciL = lidx % 10u; let cjL = lidx / 10u;
  let icL = ic0 + ciL; let jcL = jc0 + cjL;
  let validCL = (lidx < 100u && icL < nnxC && jcL < P.nnyC);
#endif
#if F16_X && PROLONG
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
#endif
#if F16_XC
  let nPlaneCP = P.strideC * P.nnyC * ((P.nnzC + 1u) >> 1u);
#endif
#if F16_X && PROLONG
  let invScX = 1.0 / max(S[169u], 1e-30);
#endif
#if F16_B && PROLONG
  let invScB = 1.0 / max(S[168u] * ${B_SCALE_MUL}, 1e-30);
#endif
#if F16_X && PROLONG
  let scY = S[169u];
#endif
#if F16_XC
  let invScC = 1.0 / max(S[169u], 1e-30);
#endif
#if PROLONG
  // Preload 10x10 coarse tile for bz0 - 1 (odd!)
  if (lidx < 100u) {
    var c0 = vec3f(0.0); var c1 = vec3f(0.0);
    if (bz0 - 1 >= 0 && validCL) {
      let K0 = u32(bz0 - 1) >> 1u;
#endif
#if !F16_XC && PROLONG
      if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0); }
      if (K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u); }
#endif
#if F16_XC
      if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0, nPlaneCP, invScC); }
      if (K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u, nPlaneCP, invScC); }
#endif
#if PROLONG
    }
    sh1x[lidx] = c0.x; sh1y[lidx] = c0.y; sh1z[lidx] = c0.z;
    sh2x[lidx] = c1.x; sh2y[lidx] = c1.y; sh2z[lidx] = c1.z;
  }
  workgroupBarrier();
#endif
  {
#if !F16_B && !PROLONG
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1);
#endif
#if F16_B && !PROLONG
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1, nPlaneP, invScX);
#endif
#if !F16_X && PROLONG
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1, ic0, jc0, 1u);
#endif
#if F16_X && PROLONG
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1, nPlaneP, invScX, ic0, jc0, 1u);
#endif
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
#if !F16_B && !PROLONG
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1);
#endif
#if F16_B && !PROLONG
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1, nPlaneP, invScX);
#endif
#if !F16_X && PROLONG
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1, ic0, jc0, 1u);
#endif
#if F16_X && PROLONG
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1, nPlaneP, invScX, ic0, jc0, 1u);
#endif
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }
  workgroupBarrier();
  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
  var prevE = 0.0;
  var curSlot = 0u;
#if F16_X
  var yEven = vec3f(0.0);
#endif
#if DOT
  var accRZ = 0.0; var accRR = 0.0; var maxR = 0.0; var maxZ = 0.0;
#endif
  for (var ez = bz0 - 1; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let zLoad = ez + 1;
#if PROLONG
    let ozL = u32(zLoad) & 1u;
    if (lidx < 100u) {
      var c0 = vec3f(0.0); var c1 = vec3f(0.0);
      if (zLoad >= 0 && zLoad < i32(P.nnz) && validCL) {
        let K0 = u32(zLoad) >> 1u;
#endif
#if !F16_XC && PROLONG
        if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0); }
        if (ozL != 0u && K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u); }
#endif
#if F16_XC
        if (K0 < P.nnzC) { c0 = loadC(icL, jcL, K0, nPlaneCP, invScC); }
        if (ozL != 0u && K0 + 1u < P.nnzC) { c1 = loadC(icL, jcL, K0 + 1u, nPlaneCP, invScC); }
#endif
#if PROLONG
      }
      sh1x[lidx] = c0.x; sh1y[lidx] = c0.y; sh1z[lidx] = c0.z;
      if (ozL != 0u) { sh2x[lidx] = c1.x; sh2y[lidx] = c1.y; sh2z[lidx] = c1.z; }
    }
    workgroupBarrier();
#endif
    {
#if !F16_B && !PROLONG
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad);
#endif
#if F16_B && !PROLONG
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad, nPlaneP, invScX);
#endif
#if !F16_X && PROLONG
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad, ic0, jc0, ozL);
#endif
#if F16_X && PROLONG
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad, nPlaneP, invScX, ic0, jc0, ozL);
#endif
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
#if !F16_B && !PROLONG
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad);
#endif
#if F16_B && !PROLONG
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad, nPlaneP, invScX);
#endif
#if !F16_X && PROLONG
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad, ic0, jc0, ozL);
#endif
#if F16_X && PROLONG
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad, nPlaneP, invScX, ic0, jc0, ozL);
#endif
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }
    workgroupBarrier();
    var f0 = vec3f(0.0); var f1 = vec3f(0.0); var f2 = vec3f(0.0); var f3 = vec3f(0.0);
    var nf4 = vec3f(0.0); var nf5 = vec3f(0.0); var nf6 = vec3f(0.0); var nf7 = vec3f(0.0);
    var curE = 0.0;
#if !PROLONG
    let siSelf = curOff + ly * 17u + lx; let u_self = vec3f(suX[siSelf], suY[siSelf], suZ[siSelf]);
#endif
    if (validXY && ez >= 0 && ez < i32(P.nez)) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      curE = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
      let F = hadamardApply(
#if !PROLONG
        u_self,
#else
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
#endif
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
#if PROLONG
          let si = curOff + ly * 17u + lx; let u_self = vec3f(suX[si], suY[si], suZ[si]);
#endif
          let m = nodeMask(&MASK, u32(ox), u32(oy), u32(ez), P.nnx, P.nny);
#if !F16_B
          let b_val = loadBRaw(ox, oy, ez) * m;
#else
          let b_val = loadBRaw(ox, oy, ez, nPlaneP, invScB) * m;
#endif
          let delta = P.omega * solveBlock3x3(e0, e1, e2, e3, e4, e5, e6, e7, b_val - a, m);
          let u_new = (u_self + delta) * m;
#if !F16_X
          let idx = (u32(ez) * P.nny + u32(oy)) * P.stride + u32(ox);
          Y[idx] = u_new.x;
          Y[idx + P.nPlane] = u_new.y;
          Y[idx + 2u * P.nPlane] = u_new.z;
#else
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
#endif
#if DOT
          accRZ += dot(b_val, u_new);
          accRR += dot(b_val, b_val);
          let ar = abs(b_val);
          maxR = max(maxR, max(ar.x, max(ar.y, ar.z)));
          let az = abs(u_new);
          maxZ = max(maxZ, max(az.x, max(az.y, az.z)));
#endif
        }
      }
#if !PROLONG
    } else {
      workgroupBarrier();
#endif
    }
#if PROLONG
    workgroupBarrier();
#endif
    pf4 = nf4; pf5 = nf5; pf6 = nf6; pf7 = nf7;
    prevE = curE;
    curSlot = nxtSlot;
  }
#if DOT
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
#if SPARSE
    let wgIdx = tId;
#else
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
#endif
    PART[wgIdx] = vec4f(sh1x[0], sh1y[0], sh2x[0], sh2y[0]);
  }
#endif
}
