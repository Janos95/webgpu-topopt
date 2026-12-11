// Solver kernel family 'copyb': Y[0 .. n4) = X[0 .. n4), elements of 16 bytes, `per` of them per thread. A workgroup
// takes 256 * per consecutive elements, its threads side by side in each of the `per` rounds. The copies that the
// solver switches on the GPU use it: a switched-off kernel still launches its workgroups, and this one has 1/64 of
// the workgroups of a copy of one word per thread.
struct U { n4: u32, per: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> Y: array<vec4u>;
@group(0) @binding(2) var<storage, read> X: array<vec4u>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_index) lid: u32, @builtin(num_workgroups) nw: vec3u) {
  let base = (wid.y * nw.x + wid.x) * P.per * 256u + lid;
  for (var j = 0u; j < P.per; j++) {
    let i = base + j * 256u;
    if (i < P.n4) { Y[i] = X[i]; }
  }
}
