// Solver kernel family 'tilemark': Y[i] = vNew where Y[i] == vOld, for i < n (the state of the level-1 tiles of the
// sparse state step: 1 active, 0 without an active node and zeroed, 2 without an active node but not zeroed yet).
struct U { n: u32, vOld: u32, vNew: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> Y: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i < P.n) { if (Y[i] == P.vOld) { Y[i] = P.vNew; } }
}
