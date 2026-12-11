// Solver kernel family 'redfin'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nparts: u32, s0: i32, s1: i32, s2: i32, s3: i32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var acc = vec4f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { acc += PART[i]; }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let r = sh[0];
    if (P.s0 >= 0) { S[P.s0] = r.x; }
    if (P.s1 >= 0) { S[P.s1] = r.y; }
    if (P.s2 >= 0) { S[P.s2] = r.z; }
    if (P.s3 >= 0) { S[P.s3] = r.w; }
  }
}
