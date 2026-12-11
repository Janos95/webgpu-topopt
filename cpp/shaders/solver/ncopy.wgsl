// Solver kernel family 'ncopy'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nny: u32, nnz: u32, stride: u32, nPlane: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> Y: array<u32>;
@group(0) @binding(2) var<storage, read> X: array<u32>;
@group(0) @binding(3) var<storage, read> S: array<f32>;
#include "solver/inc/f16.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let step = nw.x * 256u;
  let invScX = 1.0 / max(S[169u], 1e-30);
  let scY = S[169u];
  for (var i = wid.x * 256u + lid; i < nTotP; i += step) {
    Y[i] = X[i];
  }
}
