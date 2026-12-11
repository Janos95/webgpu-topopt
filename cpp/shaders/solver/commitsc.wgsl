// Solver kernel family 'commitsc'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { mode: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;

@compute @workgroup_size(1)
fn main() {
  if ((P.mode & 1u) != 0u) { S[170u] = S[169u]; }
  if ((P.mode & 2u) != 0u) { S[168u] = S[171u]; }
  if ((P.mode & 4u) != 0u) { S[169u] = S[172u]; }
  if ((P.mode & 8u) != 0u) {
    S[168u] = min(S[168u], S[173u]);
    S[169u] = min(S[169u], S[174u]);
  }
}
