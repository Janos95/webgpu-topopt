// Solver kernel family 'finload'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct FinLoadU { nparts: u32, resetScales: u32, totalF: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: FinLoadU;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
#include "solver/inc/f16.wgsl"
var<workgroup> sh: array<vec2f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec2f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { acc += PART[i].xy; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let freeCnt = sh[0].x;
    let fy = select(0.0, -P.totalF / freeCnt, freeCnt > 0.5);
    let ff = freeCnt * fy * fy;
    S[162u] = fy;
    S[163u] = freeCnt;
    S[127u] = ff;
    S[48u] = 1.0;
    S[49u] = 0.0;
    S[50u] = 0.0;
    S[126u] = 1.0;
    S[160u] = 1.0;
    if (P.resetScales == 1u) {
      let absFy = max(abs(fy), 1e-20);
      let scR0 = pow2ScaleFromMax(4.0, absFy, 1.0);
      let scZ0 = pow2ScaleFromMax(4.0, absFy * 16.0, 1.0);
      S[168u] = scR0;
      S[169u] = scZ0;
      S[170u] = scZ0;
      S[171u] = scR0;
      S[172u] = scZ0;
      S[173u] = scR0;
      S[174u] = scZ0;
    } else if (P.resetScales == 2u) {
      // Live control move: keep adapted scales safe against large compliance jumps (e.g. deck moving into void)
      let absFy = max(abs(fy), 1e-20);
      let scR0 = pow2ScaleFromMax(4.0, absFy, 1.0);
      let scZSafe = pow2ScaleFromMax(4.0, absFy * 4096.0, 1.0);
      let scR = min(S[168u], scR0);
      let scZ = min(S[169u], scZSafe);
      S[168u] = scR;
      S[169u] = scZ;
      S[170u] = scZ;
      S[171u] = scR;
      S[172u] = scZ;
      S[173u] = min(S[173u], scR);
      S[174u] = min(S[174u], scZ);
    }
  }
}
