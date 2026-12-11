// Solver kernel family 'brickscan': M = bricks that hold material (a cell with phi > tol).
#include "solver/inc/bricks.wgsl"
@group(0) @binding(0) var<uniform> P: BrickU;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> M: array<u32>;
var<workgroup> bits: atomic<u32>;

@compute @workgroup_size(32, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let bx = wid.x * 32u + lid.x;
  var hit = false;
  if (bx < P.nbx) {
    for (var k = 0u; k < 4u; k++) {
      for (var j = 0u; j < 4u; j++) {
        let base = ((wid.z * 4u + k) * P.ney + wid.y * 4u + j) * P.nex + bx * 4u;
        let m = max(max(PHI[base], PHI[base + 1u]), max(PHI[base + 2u], PHI[base + 3u]));
        hit = hit || (m > P.tol);
      }
    }
  }
  if (hit) { atomicOr(&bits, 1u << lid.x); }
  workgroupBarrier();
  if (lid.x == 0u) { M[(wid.z * P.nby + wid.y) * P.wpr + wid.x] = atomicLoad(&bits); }
}
