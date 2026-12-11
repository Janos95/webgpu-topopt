// Solver kernel family 'redvc'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nparts: u32, sRZ: i32, sRR: i32, updateScales: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
#include "solver/inc/f16.wgsl"
var<workgroup> shSum: array<vec2f, 256>;
var<workgroup> shMax: array<vec2f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var aSum = vec2f(0.0);
  var aMax = vec2f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) {
    let v = PART[i];
    aSum += v.xy;
    aMax = max(aMax, v.zw);
  }
  shSum[lid] = aSum;
  shMax[lid] = aMax;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      shSum[lid] += shSum[lid + s];
      shMax[lid] = max(shMax[lid], shMax[lid + s]);
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    if (P.sRZ >= 0) { S[P.sRZ] = shSum[0].x; }
    if (P.sRR >= 0) { S[P.sRR] = shSum[0].y; }
    if (P.updateScales != 0u) {
      S[171u] = pow2ScaleFromMax(4.0, shMax[0].x, S[168u]);
      S[172u] = pow2ScaleFromMax(4.0, shMax[0].y, S[169u]);
    }
  }
}
