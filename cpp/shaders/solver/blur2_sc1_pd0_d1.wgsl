// Solver kernel 'blur2_sc1_pd0_d1'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
@group(0) @binding(3) var<storage, read> PHI: array<f32>;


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

var<workgroup> sh: array<f32, 2368>;


fn applyScale(vScaled: f32, ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  let v = vScaled * ${G_INV_SCALE};
  let idx = ez * sxy + ey * P.nex + ex;
  let ce = PHI[idx];
  let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 0.35);
  let h = 2.0 * P.nun + P.gamn * dw / P.eps + abs(v) / max(P.mv, 1e-4) + 1e-30;
  return -v / h;
}


@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y;
  let ex = wid.x * 32u + lx;
  let ey = wid.y;
  let bz = wid.z * 64u;
  if (ey >= P.ney || bz >= P.nez) { return; }
  let tileD = min(64u, P.nez - bz);
  let validX = ex < P.nex;
  let sxy = P.nex * P.ney;
  let xyOff = ey * P.nex + ex;

  let halfD = tileD >> 1u;
  let zp0 = bz >> 1u;
  for (var tp = ly; tp < halfD; tp += 8u) {
    var vp = vec2f(0.0);
    if (validX) { vp = unpack2x16float(X[(zp0 + tp) * sxy + xyOff]); }
    sh[(5u + 2u * tp) * 32u + lx] = vp.x;
    sh[(5u + 2u * tp + 1u) * 32u + lx] = vp.y;
  }
  for (var h = ly; h < 10u; h += 8u) {
    let tz = select(h, tileD + h, h >= 5u);
    var val = 0.0;
    if (validX) {
      let rz = reflectIdx(i32(bz) + i32(tz) - 5, i32(P.nez));
      let vp = unpack2x16float(X[(rz >> 1u) * sxy + xyOff]);
      val = select(vp.x, vp.y, (rz & 1u) != 0u);
    }
    sh[tz * 32u + lx] = val;
  }
  workgroupBarrier();
  if (validX) {
    for (var tp = ly; tp < halfD; tp += 8u) {
      let c0 = (2u * tp + 5u) * 32u + lx;
      let c1 = c0 + 32u;
      var v0 = KW_0 * sh[c0] + KW_1 * (sh[c0 - (1u * 32u)] + sh[c0 + (1u * 32u)]) + KW_2 * (sh[c0 - (2u * 32u)] + sh[c0 + (2u * 32u)]) + KW_3 * (sh[c0 - (3u * 32u)] + sh[c0 + (3u * 32u)]) + KW_4 * (sh[c0 - (4u * 32u)] + sh[c0 + (4u * 32u)]) + KW_5 * (sh[c0 - (5u * 32u)] + sh[c0 + (5u * 32u)]);
      var v1 = KW_0 * sh[c1] + KW_1 * (sh[c1 - (1u * 32u)] + sh[c1 + (1u * 32u)]) + KW_2 * (sh[c1 - (2u * 32u)] + sh[c1 + (2u * 32u)]) + KW_3 * (sh[c1 - (3u * 32u)] + sh[c1 + (3u * 32u)]) + KW_4 * (sh[c1 - (4u * 32u)] + sh[c1 + (4u * 32u)]) + KW_5 * (sh[c1 - (5u * 32u)] + sh[c1 + (5u * 32u)]);
      let ez0 = bz + 2u * tp;
      let ez1 = ez0 + 1u;

      v0 = applyScale(v0, ex, ey, ez0, sxy);
      v1 = applyScale(v1, ex, ey, ez1, sxy);
      Y[(zp0 + tp) * sxy + xyOff] = pack2f16(v0, v1, ${D_SCALE});

    }
  }

}
