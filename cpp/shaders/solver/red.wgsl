// Solver kernel family 'red'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { n: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
var<workgroup> sh0: array<vec4f, 256>;
var<workgroup> sh1: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  var a0 = vec4f(0.0); var a1 = vec4f(0.0);
  let stride = nw.x * 256u;
  for (var i = wid.x * 256u + lid; i < P.n; i += stride) {
    var c0 = vec4f(0.0); var c1 = vec4f(0.0);
    c0.x = A[i] * B[i];
    a0 += c0; a1 += c1;
  }
  sh0[lid] = a0; sh1[lid] = a1;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh0[lid] += sh0[lid + s]; sh1[lid] += sh1[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[2u * wid.x] = sh0[0]; PART[2u * wid.x + 1u] = sh1[0]; }
}
