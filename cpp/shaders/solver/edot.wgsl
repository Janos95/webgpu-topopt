// Solver kernel family 'edot'. Flags: F16_Z.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct GridU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: GridU;
#if !F16_Z
@group(0) @binding(1) var<storage, read> Z: array<f32>;
#else
@group(0) @binding(1) var<storage, read> Z: array<u32>;
#endif
@group(0) @binding(2) var<storage, read> E: array<u32>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;
@group(0) @binding(4) var<storage, read_write> PART: array<vec4f>;
#if F16_Z
@group(0) @binding(5) var<storage, read> S: array<f32>;
#endif
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
#if !F16_Z
fn loadZRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let idx = (u32(iz) * P.nny + u32(iy)) * P.stride + u32(ix);
  return vec3f(Z[idx], Z[idx + P.nPlane], Z[idx + 2u * P.nPlane]);
}
#else
#include "solver/inc/load_z.wgsl"
#endif
var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
#if !F16_Z
fn loadNode(ix: i32, iy: i32, iz: i32) -> vec3f {
#else

fn loadNode(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnx) || iy < 0 || iy >= i32(P.nny) || iz < 0 || iz >= i32(P.nnz)) { return vec3f(0.0); }
  let m = nodeMask(&MASK, u32(ix), u32(iy), u32(iz), P.nnx, P.nny);
#if !F16_Z
  return loadZRaw(ix, iy, iz) * m;
#else
  return loadZRaw(ix, iy, iz, nPlaneP, invSc) * m;
#endif
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = i32(wid.x * 16u); let by = i32(wid.y * 16u);
  let bz0 = i32(wid.z * ${BZ_U}); let bz1 = min(bz0 + ${BZ}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let eXY = u32(ey) * P.nex + u32(ex);
  let eSlice = P.nex * P.ney;
#if F16_Z
  let nPlaneP = P.stride * P.nny * ((P.nnz + 1u) >> 1u); let invSc = 1.0 / max(S[169u], 1e-30);
#endif
  for (var t = lidx; t < 289u; t += 256u) {
    let tx = i32(t % 17u); let ty = i32(t / 17u);
#if !F16_Z
    let v = loadNode(bx + tx, by + ty, bz0);
#else
    let v = loadNode(bx + tx, by + ty, bz0, nPlaneP, invSc);
#endif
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
#if !F16_Z
      let v = loadNode(bx + tx, by + ty, ez + 1);
#else
      let v = loadNode(bx + tx, by + ty, ez + 1, nPlaneP, invSc);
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
      acc += select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE} * se;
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
}
