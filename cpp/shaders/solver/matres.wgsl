// Solver kernel family 'matres'. Flags: MODE (matvec | resid), LOAD (B | L | RL), JAC0, F16_X, F16_Z, SPARSE.
// SPARSE: dispatched over the active tiles; MASK is the mask of the active nodes, and X is read as it is (its fixed
// directions hold zeros), so that the frozen values outside the active set enter the residual.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct GridU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  omega0: f32, p0: u32, p1: u32, p2: u32,
};
@group(0) @binding(0) var<uniform> P: GridU;
#if !F16_X
@group(0) @binding(1) var<storage, read> X: array<f32>;
#else
@group(0) @binding(1) var<storage, read> X: array<u32>;
#endif
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<storage, read> E: array<u32>;
@group(0) @binding(5) var<storage, read> MASK: array<u32>;
#if F16_X || F16_Z || LOAD == RL
@group(0) @binding(6) var<storage, read> S: array<f32>;
#endif
#if !F16_Z && JAC0
@group(0) @binding(7) var<storage, read_write> ZTMP: array<f32>;
#endif
#if F16_Z
@group(0) @binding(7) var<storage, read_write> ZTMP: array<u32>;
#endif
#if LOAD != B
struct LoadU {
#endif
#if LOAD == L
  nnx: u32, nny: u32, nnz: u32, iy: u32,
#endif
#if LOAD == RL
  nnx: u32, nny: u32, nnz: u32, iy0: u32,
#endif
#if LOAD != B
  ix0: u32, ix1: u32, iz0: u32, iz1: u32,
#endif
#if LOAD == L
  fy: f32, p0: u32, p1: u32, p2: u32,
#endif
#if LOAD == RL
  fy: f32, iy1: u32, p1: u32, p2: u32,
#endif
#if LOAD != B
};
@group(0) @binding(9) var<uniform> L: LoadU;
#endif
#if LOAD == RL
@group(0) @binding(10) var LOAD_TEX: texture_2d<u32>;
#endif
#if LOAD != B
fn loadAt(ix: u32, iy: u32, iz: u32) -> vec3f {
#endif
#if LOAD == L
  let on = (iy == L.iy && ix >= L.ix0 && ix <= L.ix1 && iz >= L.iz0 && iz <= L.iz1);
  return vec3f(0.0, select(0.0, L.fy, on), 0.0);
#endif
#if LOAD == RL
  if (iy < L.iy0 || iy > L.iy1 || ix < L.ix0 || ix > L.ix1 || iz < L.iz0 || iz > L.iz1) { return vec3f(0.0); }
  let code = textureLoad(LOAD_TEX, vec2u(ix, iz), 0).r;
  return vec3f(0.0, select(0.0, S[162u], code == iy + 1u), 0.0);
#endif
#if LOAD != B
}
#endif
#if SPARSE
@group(0) @binding(11) var TILES: texture_2d<u32>;
#endif
#include "solver/inc/f16.wgsl"
#if (F16_Z && LOAD == L) || (!F16_Z && LOAD != L) || !JAC0
#include "solver/inc/elasticity.wgsl"
#else
const K_LAM16: f32 = 0.0360576923;
const K_2MU16: f32 = 0.0480769231;
const K_MU16:  f32 = 0.0240384615;
const K_B1:    f32 = 0.0360576923;
const K_B2:    f32 = 0.0120192308;
const K_S2:    f32 = 0.00801282051;
const K_XYZ:   f32 = 0.0146901709;
const D0_BLK:  f32 = 0.235042735;
const C0_BLK:  f32 = 0.0801282051;
#endif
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
var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
var<workgroup> sh1x: array<f32, 256>;
var<workgroup> sh1y: array<f32, 256>;
var<workgroup> sh1z: array<f32, 256>;
var<workgroup> sh2x: array<f32, 256>;
var<workgroup> sh2y: array<f32, 256>;
var<workgroup> sh2z: array<f32, 256>;
#if JAC0
var<workgroup> shE: array<vec2f, 256>;
#endif
#if !F16_X
fn loadNode(ix: i32, iy: i32, iz: i32) -> vec3f {
#else

fn loadNode(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invScX: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
#if SPARSE
  return loadXRaw(ix, iy, iz);
#else
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
#endif
#if !F16_X && !SPARSE
  return loadXRaw(ix, iy, iz) * m;
#endif
#if F16_X
  return loadXRaw(ix, iy, iz, nPlaneP, invScX) * m;
#endif
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
  let bx = i32(tw.x * 15u); let by = i32(tw.y * 15u);
  let bz0 = i32(tw.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nnz));
  let ex = bx - 1 + i32(lx); let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nex) && ey >= 0 && ey < i32(P.ney));
  let eXY = u32(max(ey, 0)) * P.nex + u32(max(ex, 0));
  let eSlice = P.nex * P.ney;
#if F16_X || F16_Z
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
#endif
#if F16_X
  let invScX = 1.0 / max(S[170u], 1e-30);
#endif
#if F16_Z
  let scZ = S[169u];
#endif
  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);
  {
#if !F16_X
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1);
#else
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, bz0 - 1, nPlaneP, invScX);
#endif
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
#if !F16_X
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1);
#else
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, bz0 - 1, nPlaneP, invScX);
#endif
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }
  workgroupBarrier();
  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
#if JAC0
  var prevE = 0.0;
#endif
  var curSlot = 0u;
#if F16_Z
  var zEven = vec3f(0.0);
#endif
  for (var ez = bz0 - 1; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    {
#if !F16_X
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, ez + 1);
#else
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, ez + 1, nPlaneP, invScX);
#endif
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
#if !F16_X
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, ez + 1);
#else
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, ez + 1, nPlaneP, invScX);
#endif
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
#if (F16_Z && LOAD == L) || (!F16_Z && LOAD != L) || !JAC0
      curE = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
#else
      curE = select(ep.x, ep.y, (ez & 1) != 0) * 0.000488281250;
#endif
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
#if JAC0
      shE[lidx] = vec2f(curE, prevE);
#endif
      workgroupBarrier();
      var rowBot = p0; var rowTop = p2;
#if JAC0
      var e15 = vec2f(0.0);
#endif
      if (lx >= 1u) {
        let lm = lidx - 1u;
        rowBot += vec3f(sh1x[lm], sh1y[lm], sh1z[lm]);
        rowTop += vec3f(sh2x[lm], sh2y[lm], sh2z[lm]);
#if JAC0
        e15 = shE[lm];
#endif
      }
      workgroupBarrier();
      sh1x[lidx] = rowTop.x; sh1y[lidx] = rowTop.y; sh1z[lidx] = rowTop.z;
#if JAC0
      shE[lidx] = vec2f(curE, e15.x); sh2x[lidx] = prevE; sh2y[lidx] = e15.y;
#endif
      workgroupBarrier();
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u); let oy = by + i32(ly - 1u);
        if (ox < i32(P.nnx) && oy < i32(P.nny)) {
          let ym = lidx - 16u;
          let a = rowBot + vec3f(sh1x[ym], sh1y[ym], sh1z[ym]);
          let m = nodeMask(&MASK, u32(ox), u32(oy), u32(ez), P.nnx, P.nny);
#if LOAD == B
          let out = a * m;
#else
          let out = (loadAt(u32(ox), u32(oy), u32(ez)) - a) * m;
#endif
          let outIdx = (u32(ez) * P.nny + u32(oy)) * P.stride + u32(ox);
          Y[outIdx] = out.x;
          Y[outIdx + P.nPlane] = out.y;
          Y[outIdx + 2u * P.nPlane] = out.z;
#if JAC0
          let e23 = shE[ym];
          let z0 = P.omega0 * solveBlock3x3(curE, e15.x, e23.x, e23.y, prevE, e15.y, sh2x[ym], sh2y[ym], out, m);
#endif
#if !F16_Z && JAC0
          let zIdx = (u32(ez) * P.nny + u32(oy)) * P.stride + u32(ox);
          ZTMP[zIdx] = z0.x;
          ZTMP[zIdx + P.nPlane] = z0.y;
          ZTMP[zIdx + 2u * P.nPlane] = z0.z;
#endif
#if F16_Z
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
#endif
        }
      }
    } else {
      workgroupBarrier();
    }
    pf4 = nf4; pf5 = nf5; pf6 = nf6; pf7 = nf7;
#if JAC0
    prevE = curE;
#endif
    curSlot = nxtSlot;
  }
}
