// Solver kernel family 'redvoid': the part of r.z that lies in inactive tiles (sum of |PART[t].x| over those node
// tiles; a tile's own sum can be negative) -> S[204].
struct U { nparts: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read> FLAGS: array<u32>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = 0.0;
  for (var i = lid; i < P.nparts; i += 256u) { if (FLAGS[i] == 0u) { acc += abs(PART[i].x); } }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { S[204u] = sh[0]; }
}
