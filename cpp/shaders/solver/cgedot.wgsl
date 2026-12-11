// Solver kernel family 'cgedot'. Flags: F16_Z, F16_P.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct CgEnergyU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: CgEnergyU;
#if !F16_P
@group(0) @binding(1) var<storage, read> Z: array<f32>;
@group(0) @binding(2) var<storage, read> PIN: array<f32>;
#else
@group(0) @binding(1) var<storage, read> Z: array<u32>;
@group(0) @binding(2) var<storage, read> PIN: array<u32>;
#endif
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read> E: array<u32>;
@group(0) @binding(5) var<storage, read> MASK: array<u32>;
@group(0) @binding(6) var<storage, read> S: array<f32>;
#if !F16_P
@group(0) @binding(7) var<storage, read_write> POUT: array<f32>;
#else
@group(0) @binding(7) var<storage, read_write> POUT: array<u32>;
#endif
@group(0) @binding(8) var<storage, read_write> PART: array<vec4f>;
#if SPARSE
@group(0) @binding(11) var TILES: texture_2d<u32>;
#endif
#include "solver/inc/f16.wgsl"
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
#if !F16_P
fn loadZRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(Z[idx], Z[idx + P.nPlane], Z[idx + 2u * P.nPlane]);
}

fn loadPinRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
#else
#include "solver/inc/load_z.wgsl"

fn loadPinRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
#if !F16_P
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(PIN[idx], PIN[idx + P.nPlane], PIN[idx + 2u * P.nPlane]);
#else
  let pidx = ((u32(iz) >> 1u) * P.nny + u32(iy)) * P.stride + u32(ix);
  let px = unpack2x16float(PIN[pidx]);
  let py = unpack2x16float(PIN[pidx + nPlaneP]);
  let pz = unpack2x16float(PIN[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
#endif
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
#include "solver/inc/tile.wgsl"
  let bx = i32(tw.x * 16u); let by = i32(tw.y * 16u);
  let bz0 = i32(tw.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nez));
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
#if F16_P
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u);
  let invScZ = 1.0 / max(S[169u], 1e-30);
  let invScPin = 1.0 / max(S[170u], 1e-30); let scPout = S[169u];
#endif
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
#if !F16_P
      pv = loadZRaw(nx, ny, bz0);
      if (hasBeta) { pv += beta * loadPinRaw(nx, ny, bz0); }
#else
      pv = loadZRaw(nx, ny, bz0, nPlaneP, invScZ);
      if (hasBeta) { pv += beta * loadPinRaw(nx, ny, bz0, nPlaneP, invScPin); }
#endif
      pv *= m;
      let own = (tx < 16 || nx == i32(P.nex)) && (ty < 16 || ny == i32(P.ney));
      if (own) {
        if (hasBeta) { accPR += dot(pv, loadRRaw(nx, ny, bz0)); }
#if !F16_P
        let idxO = (uz * P.nny + uy) * P.stride + ux;
        POUT[idxO] = pv.x; POUT[idxO + P.nPlane] = pv.y; POUT[idxO + 2u * P.nPlane] = pv.z;
#endif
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
#if !F16_P
        pv = loadZRaw(nx, ny, zLoad);
        if (hasBeta) { pv += beta * loadPinRaw(nx, ny, zLoad); }
#else
        pv = loadZRaw(nx, ny, zLoad, nPlaneP, invScZ);
        if (hasBeta) { pv += beta * loadPinRaw(nx, ny, zLoad, nPlaneP, invScPin); }
#endif
        pv *= m;
        let own = ownZ && (tx < 16 || nx == i32(P.nex)) && (ty < 16 || ny == i32(P.ney));
        if (own) {
          if (hasBeta) { accPR += dot(pv, loadRRaw(nx, ny, zLoad)); }
#if !F16_P
          let idxO = (uz * P.nny + uy) * P.stride + ux;
          POUT[idxO] = pv.x; POUT[idxO + P.nPlane] = pv.y; POUT[idxO + 2u * P.nPlane] = pv.z;
#else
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
#endif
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
#if SPARSE
    let wgIdx = tId;
#else
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
#endif
    PART[wgIdx] = vec4f(suX[0], suY[0], 0.0, 0.0);
  }
}
