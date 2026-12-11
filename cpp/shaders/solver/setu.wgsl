// Solver kernel family 'setu': Y[i] = v (a flag that the update program sets on the GPU).
struct U { i: u32, v: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> Y: array<u32>;

@compute @workgroup_size(1)
fn main() { Y[P.i] = P.v; }
