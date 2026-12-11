// Solver kernel 'blur0_sc0_pd0_d1'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;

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

var<workgroup> sh: array<vec2f, 266>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x;
  let bx = wid.x * 256u;
  let ey = wid.y;
  let zp = wid.z;
  if (bx >= P.nex || ey >= P.ney || zp >= (P.nez >> 1u)) { return; }
  let tileW = min(256u, P.nex - bx);
  let rowBase = (zp * P.ney + ey) * P.nex;
  if (lx < tileW) { sh[lx + 5u] = unpack2x16float(X[rowBase + bx + lx]); }
  if (lx < 10u) {
    let t = select(lx, tileW + lx, lx >= 5u);
    let rx = reflectIdx(i32(bx) + i32(t) - 5, i32(P.nex));
    sh[t] = unpack2x16float(X[rowBase + rx]);
  }
  workgroupBarrier();
  if (lx < tileW) {
    let c = lx + 5u;
    let out = KW_0 * sh[c] + KW_1 * (sh[c - 1u] + sh[c + 1u]) + KW_2 * (sh[c - 2u] + sh[c + 2u]) + KW_3 * (sh[c - 3u] + sh[c + 3u]) + KW_4 * (sh[c - 4u] + sh[c + 4u]) + KW_5 * (sh[c - 5u] + sh[c + 5u]);
    Y[rowBase + bx + lx] = pack2f16v(out, 1.0);
  }
}
