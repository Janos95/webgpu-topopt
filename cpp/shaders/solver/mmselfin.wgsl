// Solver kernel family 'mmselfin'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec4f(0.0);
  for (var i = lid; i < P.p0; i += 256u) { acc += PART[i]; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (lid < st) { sh[lid] += sh[lid + st]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let b = P.sbase;
    let dm = sh[0];
    S[b] = dm.x; S[b + 1u] = dm.y; S[b + 2u] = dm.z; S[b + 3u] = dm.w; S[b + 4u] = 0.0;
    var best = 0.0; var k = -1;
    let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
    if (ok) {
      if (dm.x < best) { best = dm.x; k = 0; }
      if (dm.y < best) { best = dm.y; k = 1; }
      if (dm.z < best) { best = dm.z; k = 2; }
      if (dm.w < best) { best = dm.w; k = 3; }
    }
    S[b + 5u] = f32(k);
    let sc = S[126u];
    var step = 0.0;
    if (k == 0) { step = P.s0 * sc; }
    else if (k == 1) { step = P.s1 * sc; }
    else if (k == 2) { step = P.s2 * sc; }
    else if (k == 3) { step = P.s3 * sc; }
    S[b + 6u] = step;
    if (ok && k == 0) { S[126u] = min(sc * 2.0, P.smax); }
    if (ok && (k == 3 || k < 0)) { S[126u] = max(sc * 0.5, 1e-3); }
  }
}
