// Solver kernel family 'vscale': V *= S[ia] / (S[ia] - S[ib]), the step along V itself that minimizes the elastic
// energy (S[ia] = f.V, S[ib] = f.V - V.K V). Used once after a takeover from the coarse grid: the interpolated
// displacement is right in shape but belongs to a slightly stiffer discretization and design.
struct U { n: u32, ia: u32, ib: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= P.n) { return; }
  let fv = S[P.ia]; let vKv = fv - S[P.ib];
  if (!(fv > 0.0) || !(vKv > 0.0)) { return; }
  let s = fv / vKv;
  if (!(s > 0.25 && s < 4.0)) { return; }
  V[i] *= s;
}
