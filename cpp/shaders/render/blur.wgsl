// separable f32 blur pass along one axis (AXIS = 0, 1, 2); only used for the first smooth-1 rounds when smooth >= 2
#include "render/prep_head.wgsl"
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> B: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= U.nx * U.ny * U.nz) { return; }
#if AXIS == 0
  let c = i % U.nx;
  let m = select(A[i], A[i - 1u], c > 0u);
  let p = select(A[i], A[i + 1u], c + 1u < U.nx);
#elif AXIS == 1
  let c = (i / U.nx) % U.ny;
  let m = select(A[i], A[i - U.nx], c > 0u);
  let p = select(A[i], A[i + U.nx], c + 1u < U.ny);
#else
  let c = i / (U.nx * U.ny);
  let m = select(A[i], A[i - U.nx * U.ny], c > 0u);
  let p = select(A[i], A[i + U.nx * U.ny], c + 1u < U.nz);
#endif
  B[i] = 0.25 * m + 0.5 * A[i] + 0.25 * p;
}
