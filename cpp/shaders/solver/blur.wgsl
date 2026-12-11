// Solver kernel family 'blur'. Flags: AXIS (0 | 1 | 2), SCALE, MASK (0 | 1 | 2), TMASK.
// TMASK: in an update whose design step runs on the active design tiles (SW[210] = 1), the pass is limited to the
// parts of 16 cells that have such a tile within reach: NEED (from blurmask.wgsl with BITS) has a bit per part of
// the workgroup's cells. A thread writes its outputs in needed parts only and reads what those are computed from.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
#if MASK == 1
struct PadU { x0: u32, x1: u32, y0: u32, y1: u32, z0: u32, z1: u32, en: u32, p0: u32 };
@group(0) @binding(8) var<uniform> PAD: PadU;
#endif
#if MASK == 2
@group(0) @binding(8) var<storage, read> REG: array<u32>;
#endif
#if MASK != 0
fn inPad(ex: u32, ey: u32, ez: u32) -> bool {
#endif
#if MASK == 1
  return PAD.en != 0u && ex >= PAD.x0 && ex <= PAD.x1 && ey >= PAD.y0 && ey <= PAD.y1 && ez >= PAD.z0 && ez <= PAD.z1;
#endif
#if MASK == 2
  let idx = (ez * P.ney + ey) * P.nex + ex;
  return ((REG[idx >> 4u] >> ((idx & 15u) * 2u)) & 3u) != 0u;
#endif
#if MASK != 0
}
#endif
#if SCALE
@group(0) @binding(3) var<storage, read> PHI: array<f32>;
#endif
#if TMASK
@group(0) @binding(9) var<storage, read> NEED: array<u32>;
fn bit(n: u32, i: u32) -> bool { return ((n >> i) & 1u) != 0u; }
@group(0) @binding(10) var<storage, read> SW: array<f32>;
#endif
#include "solver/inc/f16.wgsl"
const KW_0: f32 = 0.251757875;
const KW_1: f32 = 0.207842304;
const KW_2: f32 = 0.115494912;
const KW_3: f32 = 0.0413614080;
const KW_4: f32 = 0.00862617600;
const KW_5: f32 = 0.000796262400;

fn reflectIdx(idx: i32, lim: i32) -> u32 {
  var q = idx;
  loop {
    if (q < 0) { q = -1 - q; }
    else if (q >= lim) { q = 2 * lim - 1 - q; }
    else { break; }
  }
  return u32(q);
}
#if AXIS == 0
var<workgroup> sh: array<vec2f, 266>;

@compute @workgroup_size(256, 1, 1)
#endif
#if AXIS == 1
var<workgroup> sh: array<u32, 2368>;
#endif
#if AXIS == 2
var<workgroup> sh: array<f32, 2368>;
#endif
#if SCALE
fn applyScale(vScaled: f32, ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  let v = vScaled * ${G_INV_SCALE};
  let idx = ez * sxy + ey * P.nex + ex;
  let ce = PHI[idx];
  let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 0.35);
  let h = 2.0 * P.nun + P.gamn * dw / P.eps + abs(v) / max(P.mv, 1e-4) + 1e-30;
  return -v / h;
}
#endif
#if AXIS != 0
@compute @workgroup_size(32, 8, 1)
#endif

fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
#if TMASK && AXIS == 0
  let need = select(0xffffffffu, NEED[(wid.z * P.ney + wid.y) * ((P.nex + 255u) / 256u) + wid.x], SW[210u] > 0.5);
#endif
#if TMASK && AXIS == 1
  let need = select(0xffffffffu, NEED[(wid.z * ((P.ney + 63u) / 64u) + wid.y) * ((P.nex + 31u) / 32u) + wid.x], SW[210u] > 0.5);
#endif
#if TMASK && AXIS == 2
  let need = select(0xffffffffu, NEED[(wid.z * P.ney + wid.y) * ((P.nex + 31u) / 32u) + wid.x], SW[210u] > 0.5);
#endif
#if TMASK
  if (need == 0u) { return; }
#endif
#if AXIS == 0
  let lx = lid.x;
  let bx = wid.x * 256u;
  let ey = wid.y;
#else
  let lx = lid.x; let ly = lid.y;
  let ex = wid.x * 32u + lx;
#endif
#if AXIS == 1
  let by = wid.y * 64u;
#endif
#if AXIS != 2
  let zp = wid.z;
#endif
#if AXIS == 0
  if (bx >= P.nex || ey >= P.ney || zp >= (P.nez >> 1u)) { return; }
  let tileW = min(256u, P.nex - bx);
  let rowBase = (zp * P.ney + ey) * P.nex;
#if TMASK
  // (parts: 16 cells along x; cell lx is read by the outputs within 5 cells of it)
  if (lx < tileW && (bit(need, (max(lx, 5u) - 5u) >> 4u) || bit(need, min(lx + 5u, tileW - 1u) >> 4u))) {
    sh[lx + 5u] = unpack2x16float(X[rowBase + bx + lx]);
  }
  if (lx < 10u && bit(need, select(0u, (tileW - 1u) >> 4u, lx >= 5u))) {
#else
  if (lx < tileW) { sh[lx + 5u] = unpack2x16float(X[rowBase + bx + lx]); }
  if (lx < 10u) {
#endif
    let t = select(lx, tileW + lx, lx >= 5u);
    let rx = reflectIdx(i32(bx) + i32(t) - 5, i32(P.nex));
    sh[t] = unpack2x16float(X[rowBase + rx]);
#endif
#if AXIS == 1
  if (by >= P.ney || zp >= (P.nez >> 1u)) { return; }
  let tileH = min(64u, P.ney - by);
#endif
#if AXIS == 2
  let ey = wid.y;
  let bz = wid.z * 64u;
  if (ey >= P.ney || bz >= P.nez) { return; }
  let tileD = min(64u, P.nez - bz);
#endif
#if AXIS != 0
  let validX = ex < P.nex;
#endif
#if AXIS == 1
  let zBase = zp * P.nex * P.ney;
  let nLoad = tileH + 10u;
  for (var ty = ly; ty < nLoad; ty += 8u) {
    var val = 0u;
#endif
#if AXIS == 2
  let sxy = P.nex * P.ney;
  let xyOff = ey * P.nex + ex;
  let halfD = tileD >> 1u;
  let zp0 = bz >> 1u;
  for (var tp = ly; tp < halfD; tp += 8u) {
    var vp = vec2f(0.0);
#if TMASK
    // (parts: 16 cells in x and z, bit = 2 * pz + px; the pair 2 tp, 2 tp + 1 is read by the outputs within 5 cells)
    if (validX && (bit(need, ((max(2u * tp, 5u) - 5u) >> 4u) * 2u + (lx >> 4u)) || bit(need, (min(2u * tp + 6u, tileD - 1u) >> 4u) * 2u + (lx >> 4u)))) {
      vp = unpack2x16float(X[(zp0 + tp) * sxy + xyOff]);
    }
#else
    if (validX) { vp = unpack2x16float(X[(zp0 + tp) * sxy + xyOff]); }
#endif
    sh[(5u + 2u * tp) * 32u + lx] = vp.x;
    sh[(5u + 2u * tp + 1u) * 32u + lx] = vp.y;
  }
  for (var h = ly; h < 10u; h += 8u) {
    let tz = select(h, tileD + h, h >= 5u);
    var val = 0.0;
#endif
#if AXIS != 0
    if (validX) {
#endif
#if AXIS == 1 && TMASK
      // (parts: 16 x 16 cells in x and y, bit = 2 * py + px; row ty - 5 is read by the outputs within 5 rows of it)
      if (bit(need, ((max(ty, 10u) - 10u) >> 4u) * 2u + (lx >> 4u)) || bit(need, (min(ty, tileH - 1u) >> 4u) * 2u + (lx >> 4u))) {
        let ry = reflectIdx(i32(by) + i32(ty) - 5, i32(P.ney));
        val = X[zBase + ry * P.nex + ex];
      }
#endif
#if AXIS == 1 && !TMASK
      let ry = reflectIdx(i32(by) + i32(ty) - 5, i32(P.ney));
      val = X[zBase + ry * P.nex + ex];
#endif
#if AXIS == 2 && TMASK
      if (bit(need, select(0u, (tileD - 1u) >> 4u, h >= 5u) * 2u + (lx >> 4u))) {
        let rz = reflectIdx(i32(bz) + i32(tz) - 5, i32(P.nez));
        let vp = unpack2x16float(X[(rz >> 1u) * sxy + xyOff]);
        val = select(vp.x, vp.y, (rz & 1u) != 0u);
      }
#endif
#if AXIS == 2 && !TMASK
      let rz = reflectIdx(i32(bz) + i32(tz) - 5, i32(P.nez));
      let vp = unpack2x16float(X[(rz >> 1u) * sxy + xyOff]);
      val = select(vp.x, vp.y, (rz & 1u) != 0u);
#endif
#if AXIS != 0
    }
#endif
#if AXIS == 1
    sh[ty * 32u + lx] = val;
#endif
#if AXIS == 2
    sh[tz * 32u + lx] = val;
#endif
  }
  workgroupBarrier();
#if AXIS == 0 && TMASK
  if (lx < tileW && bit(need, lx >> 4u)) {
#endif
#if AXIS == 0 && !TMASK
  if (lx < tileW) {
#endif
#if AXIS == 0
    let c = lx + 5u;
    let out = KW_0 * sh[c] + KW_1 * (sh[c - 1u] + sh[c + 1u]) + KW_2 * (sh[c - 2u] + sh[c + 2u]) + KW_3 * (sh[c - 3u] + sh[c + 3u]) + KW_4 * (sh[c - 4u] + sh[c + 4u]) + KW_5 * (sh[c - 5u] + sh[c + 5u]);
    Y[rowBase + bx + lx] = pack2f16v(out, 1.0);
#else
  if (validX) {
#endif
#if AXIS == 1
    for (var ty = ly; ty < tileH; ty += 8u) {
#endif
#if AXIS == 1 && TMASK
      if (!bit(need, (ty >> 4u) * 2u + (lx >> 4u))) { continue; }
#endif
#if AXIS == 1
      let c = (ty + 5u) * 32u + lx;
      let out = KW_0 * unpack2x16float(sh[c]) + KW_1 * (unpack2x16float(sh[c - (1u * 32u)]) + unpack2x16float(sh[c + (1u * 32u)])) + KW_2 * (unpack2x16float(sh[c - (2u * 32u)]) + unpack2x16float(sh[c + (2u * 32u)])) + KW_3 * (unpack2x16float(sh[c - (3u * 32u)]) + unpack2x16float(sh[c + (3u * 32u)])) + KW_4 * (unpack2x16float(sh[c - (4u * 32u)]) + unpack2x16float(sh[c + (4u * 32u)])) + KW_5 * (unpack2x16float(sh[c - (5u * 32u)]) + unpack2x16float(sh[c + (5u * 32u)]));
      Y[zBase + (by + ty) * P.nex + ex] = pack2f16v(out, 1.0);
#endif
#if AXIS == 2
    for (var tp = ly; tp < halfD; tp += 8u) {
#endif
#if AXIS == 2 && TMASK
      if (!bit(need, (tp >> 3u) * 2u + (lx >> 4u))) { continue; }
#endif
#if AXIS == 2
      let c0 = (2u * tp + 5u) * 32u + lx;
      let c1 = c0 + 32u;
      var v0 = KW_0 * sh[c0] + KW_1 * (sh[c0 - (1u * 32u)] + sh[c0 + (1u * 32u)]) + KW_2 * (sh[c0 - (2u * 32u)] + sh[c0 + (2u * 32u)]) + KW_3 * (sh[c0 - (3u * 32u)] + sh[c0 + (3u * 32u)]) + KW_4 * (sh[c0 - (4u * 32u)] + sh[c0 + (4u * 32u)]) + KW_5 * (sh[c0 - (5u * 32u)] + sh[c0 + (5u * 32u)]);
      var v1 = KW_0 * sh[c1] + KW_1 * (sh[c1 - (1u * 32u)] + sh[c1 + (1u * 32u)]) + KW_2 * (sh[c1 - (2u * 32u)] + sh[c1 + (2u * 32u)]) + KW_3 * (sh[c1 - (3u * 32u)] + sh[c1 + (3u * 32u)]) + KW_4 * (sh[c1 - (4u * 32u)] + sh[c1 + (4u * 32u)]) + KW_5 * (sh[c1 - (5u * 32u)] + sh[c1 + (5u * 32u)]);
      let ez0 = bz + 2u * tp;
      let ez1 = ez0 + 1u;
#endif
#if AXIS == 2 && MASK == 0 && !SCALE
      Y[(zp0 + tp) * sxy + xyOff] = pack2f16(v0, v1, 1.0);
#endif
#if MASK != 0
      let f0 = !inPad(ex, ey, ez0);
      let f1 = !inPad(ex, ey, ez1);
      Y[(zp0 + tp) * sxy + xyOff] = pack2f16(select(0.0, v0, f0), select(0.0, v1, f1), 1.0);
#endif
#if SCALE
      v0 = applyScale(v0, ex, ey, ez0, sxy);
      v1 = applyScale(v1, ex, ey, ez1, sxy);
      Y[(zp0 + tp) * sxy + xyOff] = pack2f16(v0, v1, ${D_SCALE});
#endif
#if AXIS != 0
    }
#endif
  }
}
