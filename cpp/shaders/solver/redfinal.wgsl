// Solver kernel family 'redfinal'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nparts: u32, s0: i32, s1: i32, s2: i32, s3: i32, s4: i32, s5: i32, s6: i32, s7: i32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh0: array<vec4f, 256>;
var<workgroup> sh1: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var a0 = vec4f(0.0); var a1 = vec4f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { a0 += PART[2u * i]; a1 += PART[2u * i + 1u]; }
  sh0[lid] = a0; sh1[lid] = a1;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh0[lid] += sh0[lid + s]; sh1[lid] += sh1[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let r0 = sh0[0]; let r1 = sh1[0];
    if (P.s0 >= 0) { S[P.s0] = r0.x; }
    if (P.s1 >= 0) { S[P.s1] = r0.y; }
    if (P.s2 >= 0) { S[P.s2] = r0.z; }
    if (P.s3 >= 0) { S[P.s3] = r0.w; }
    if (P.s4 >= 0) { S[P.s4] = r1.x; }
    if (P.s5 >= 0) { S[P.s5] = r1.y; }
    if (P.s6 >= 0) { S[P.s6] = r1.z; }
    if (P.s7 >= 0) { S[P.s7] = r1.w; }
  }
}
