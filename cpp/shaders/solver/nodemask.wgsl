// Solver kernel family 'nodemask': MASKS = the free-direction bits of MASK for the nodes of active bricks, 0 for the
// others. A node belongs to the brick of the cell with its index (clamped to the grid).
#include "solver/inc/bricks.wgsl"
@group(0) @binding(0) var<uniform> P: BrickU;
@group(0) @binding(1) var<storage, read> MASK: array<u32>;
@group(0) @binding(2) var<storage, read> D: array<u32>;
@group(0) @binding(3) var<storage, read_write> MASKS: array<u32>;

fn brickOn(ix: u32, by: u32, bz: u32) -> bool {
  let bx = min(ix, P.nex - 1u) >> 2u;
  return ((D[(bz * P.nby + by) * P.wpr + (bx >> 5u)] >> (bx & 31u)) & 1u) != 0u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let mx = gid.x; let iy = gid.y; let iz = gid.z;
  if (mx >= P.maskStride) { return; }
  let idx = (iz * P.nny + iy) * P.maskStride + mx;
  let by = min(iy, P.ney - 1u) >> 2u; let bz = min(iz, P.nez - 1u) >> 2u;
  var keep = 0u;
  if (brickOn(8u * mx, by, bz)) { keep |= 0x0000ffffu; }
  if (brickOn(8u * mx + 4u, by, bz)) { keep |= 0xffff0000u; }
  MASKS[idx] = MASK[idx] & keep;
}
