// Solver kernel family 'tcopyc'. Flag: SPARSE (always 1).
// Y = X (a cell field, one f32 per cell) on the cells of the listed design tiles (16 x 16 x BZ_DESIGN cells each).
struct U { nx: u32, ny: u32, nz: u32, n: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> Y: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(11) var TILES: texture_2d<u32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
#include "solver/inc/tile.wgsl"
  let x = tw.x * 16u + lid.x; let y = tw.y * 16u + lid.y;
  if (x >= P.nx || y >= P.ny) { return; }
  let z0 = tw.z * ${BZ_DESIGN_U}; let z1 = min(z0 + ${BZ_DESIGN_U}, P.nz);
  for (var z = z0; z < z1; z++) {
    let i = (z * P.ny + y) * P.nx + x;
    Y[i] = X[i];
  }
}
