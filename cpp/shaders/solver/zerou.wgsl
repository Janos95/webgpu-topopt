// Solver kernel family 'zerou': Y[0 .. n) = 0.
struct U { n: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> Y: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i < P.n) { Y[i] = 0u; }
}
