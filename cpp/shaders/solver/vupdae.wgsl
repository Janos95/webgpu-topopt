// Solver kernel family 'vupdae'. Flags: UPDATE, RIBBON, F16_Z.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct UpdU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sRZ: u32, sPQ: u32, invCref: f32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: UpdU;
@group(0) @binding(1) var<storage, read> VIN: array<f32>;
#if !F16_Z && UPDATE
@group(0) @binding(2) var<storage, read> Z: array<f32>;
#endif
#if F16_Z
@group(0) @binding(2) var<storage, read> Z: array<u32>;
#endif
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
#if RIBBON || UPDATE
@group(0) @binding(5) var<storage, read> S: array<f32>;
#endif
#if UPDATE
@group(0) @binding(6) var<storage, read_write> VOUT: array<f32>;
#endif
@group(0) @binding(7) var<storage, read_write> AE: array<u32>;
@group(0) @binding(8) var<storage, read_write> PART: array<vec4f>;

struct LoadU {
#if !RIBBON
  nnx: u32, nny: u32, nnz: u32, iy: u32,
#else
  nnx: u32, nny: u32, nnz: u32, iy0: u32,
#endif
  ix0: u32, ix1: u32, iz0: u32, iz1: u32,
#if !RIBBON
  fy: f32, p0: u32, p1: u32, p2: u32,
#else
  fy: f32, iy1: u32, p1: u32, p2: u32,
#endif
};
@group(0) @binding(9) var<uniform> L: LoadU;
#if RIBBON
@group(0) @binding(10) var LOAD_TEX: texture_2d<u32>;
#endif

fn loadAt(ix: u32, iy: u32, iz: u32) -> vec3f {
#if !RIBBON
  let on = (iy == L.iy && ix >= L.ix0 && ix <= L.ix1 && iz >= L.iz0 && iz <= L.iz1);
  return vec3f(0.0, select(0.0, L.fy, on), 0.0);
#else
  if (iy < L.iy0 || iy > L.iy1 || ix < L.ix0 || ix > L.ix1 || iz < L.iz0 || iz > L.iz1) { return vec3f(0.0); }
  let code = textureLoad(LOAD_TEX, vec2u(ix, iz), 0).r;
  return vec3f(0.0, select(0.0, S[162u], code == iy + 1u), 0.0);
#endif
}
#if SPARSE
@group(0) @binding(11) var TILES: texture_2d<u32>;
#endif
#include "solver/inc/f16.wgsl"
#if (F16_Z && !RIBBON) || (!F16_Z && RIBBON) || !UPDATE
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
#if !F16_Z && UPDATE
fn loadZRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(Z[idx], Z[idx + P.nPlane], Z[idx + 2u * P.nPlane]);
}
#endif
#if F16_Z
#include "solver/inc/load_z.wgsl"
#endif
var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
#if !F16_Z
fn loadAndUpd(ix: i32, iy: i32, iz: i32, own: bool, alpha: f32, accFV: ptr<function, f32>) -> vec3f {
#else

fn loadAndUpd(ix: i32, iy: i32, iz: i32, own: bool, alpha: f32, accFV: ptr<function, f32>, nPlaneP: u32, invScZ: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) {
    return vec3f(0.0);
  }
  let ux = u32(ix); let uy = u32(iy); let uz = u32(iz);
  let m = nodeMask(&MASK, ux, uy, uz, P.nnx, P.nny);
  let idx = (uz * P.nny + uy) * P.stride + ux;
  var v = vec3f(VIN[idx], VIN[idx + P.nPlane], VIN[idx + 2u * P.nPlane]);
#if !F16_Z && UPDATE && !SPARSE
  if (alpha != 0.0) { v += alpha * loadZRaw(ix, iy, iz); }
#endif
#if F16_Z && !SPARSE
  if (alpha != 0.0) { v += alpha * loadZRaw(ix, iy, iz, nPlaneP, invScZ); }
#endif
#if !SPARSE
  v *= m;
#endif
  // sparse: MASK holds the active nodes only; the displacement outside stays as it is
#if !F16_Z && UPDATE && SPARSE
  if (alpha != 0.0) { v += alpha * loadZRaw(ix, iy, iz) * m; }
#endif
#if F16_Z && SPARSE
  if (alpha != 0.0) { v += alpha * loadZRaw(ix, iy, iz, nPlaneP, invScZ) * m; }
#endif
  if (own) {
#if UPDATE
    VOUT[idx] = v.x; VOUT[idx + P.nPlane] = v.y; VOUT[idx + 2u * P.nPlane] = v.z;
#endif
    *accFV += dot(loadAt(ux, uy, uz), v);
  }
  return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
  let bx = i32(tw.x * 16u); let by = i32(tw.y * 16u);
  let bz0 = i32(tw.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let eXY = u32(ey) * P.nex + u32(ex);
  let eSlice = P.nex * P.ney;
  var alpha = 0.0;
#if UPDATE
  let num = S[P.sRZ];
  let den = S[P.sPQ];
  if (den > 0.0 && num > 0.0) {
    let k = num / den;
    if (abs(k) < 3.0e38) { alpha = k; }
  }
#endif
#if F16_Z
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u); let invScZ = 1.0 / max(S[169u], 1e-30);
#endif
  var aeEven = 0.0;
  var accFV = 0.0;
  var accVKV = 0.0;
  for (var t = lidx; t < 289u; t += 256u) {
    let tx = i32(t % 17u); let ty = i32(t / 17u);
    let own = (tx < 16 || bx + tx == i32(P.nex)) && (ty < 16 || by + ty == i32(P.ney));
#if !F16_Z
    let v = loadAndUpd(bx + tx, by + ty, bz0, own, alpha, &accFV);
#else
    let v = loadAndUpd(bx + tx, by + ty, bz0, own, alpha, &accFV, nPlaneP, invScZ);
#endif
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
#if !F16_Z
      let v = loadAndUpd(bx + tx, by + ty, ez + 1, own, alpha, &accFV);
#else
      let v = loadAndUpd(bx + tx, by + ty, ez + 1, own, alpha, &accFV, nPlaneP, invScZ);
#endif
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
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
#if (F16_Z && !RIBBON) || (!F16_Z && RIBBON) || !UPDATE
      let Ee = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
#else
      let Ee = select(ep.x, ep.y, (ez & 1) != 0) * 0.000488281250;
#endif
      let aeVal = Ee * Ee * se * P.invCref;
      let sa = sqrt(max(aeVal, 0.0));
      if ((ez & 1) == 0) {
        aeEven = sa;
      } else {
        AE[(u32(ez) >> 1u) * eSlice + eXY] = pack2f16(aeEven, sa, ${AE_SCALE});
      }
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
#if SPARSE
    let wgIdx = tId;
#else
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
#endif
    PART[wgIdx] = vec4f(suX[0], suY[0], 0.0, 0.0);
  }
}
