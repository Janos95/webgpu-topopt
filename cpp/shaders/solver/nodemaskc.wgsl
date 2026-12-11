// Solver kernel family 'nodemaskc': the active-node mask of a coarse level (SolverParams::sparseCoarseMasks). A node
// of level l lies on the fine node with its index times 2^l and is active when that fine node is (see nodemask):
// MASKS = the free-direction bits of the level's MASK for those nodes, 0 for the others.
#include "solver/inc/bricks.wgsl"
struct LvU { shift: u32, maskStride: u32, nny: u32, nnz: u32 };
@group(0) @binding(0) var<uniform> P: BrickU;
@group(0) @binding(1) var<storage, read> MASK: array<u32>;
@group(0) @binding(2) var<storage, read> D: array<u32>;
@group(0) @binding(3) var<storage, read_write> MASKS: array<u32>;
@group(0) @binding(4) var<uniform> LV: LvU;

fn brickOn(ix: u32, by: u32, bz: u32) -> bool {
  let bx = min(ix, P.nex - 1u) >> 2u;
  return ((D[(bz * P.nby + by) * P.wpr + (bx >> 5u)] >> (bx & 31u)) & 1u) != 0u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let mx = gid.x; let iy = gid.y; let iz = gid.z;
  if (mx >= LV.maskStride || iy >= LV.nny || iz >= LV.nnz) { return; }
  let idx = (iz * LV.nny + iy) * LV.maskStride + mx;
  let by = min(iy << LV.shift, P.ney - 1u) >> 2u; let bz = min(iz << LV.shift, P.nez - 1u) >> 2u;
  var keep = 0u;
  for (var k = 0u; k < 8u; k++) {
    if (brickOn((8u * mx + k) << LV.shift, by, bz)) { keep |= 0xfu << (4u * k); }
  }
  MASKS[idx] = MASK[idx] & keep;
}
