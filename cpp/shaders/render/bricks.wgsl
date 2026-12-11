// Brick value = ceil(255 * max) of the stored volume over the brick's cells plus one cell on every side. A trilinear
// sample at any point of the brick (even half a cell outside) only touches those cells, so it cannot exceed the value.
#include "render/prep_head.wgsl"
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var<storage, read_write> BR: array<u32>;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= U.bx || g.y >= U.by || g.z >= U.bz) { return; }
  let lo = vec3u(max(vec3i(g * U.B) - 1, vec3i(0)));
  let hi = min(g * U.B + U.B, vec3u(U.nx, U.ny, U.nz) - 1u);
  let x0 = lo.x; let x1 = hi.x;
  var m = 0u;
  for (var z = lo.z; z <= hi.z; z++) {
    for (var y = lo.y; y <= hi.y; y++) {
      let rb = (z * U.ny + y) * U.rowWords;
      let w0 = x0 >> 2u; let w1 = x1 >> 2u; // 4 cells per u32, cells outside [x0, x1] masked to 0
      for (var w = w0; w <= w1; w++) {
        var v = V[rb + w];
        if (w == w0) { v &= 0xffffffffu << (8u * (x0 & 3u)); }
        if (w == w1) { v &= 0xffffffffu >> (8u * (3u - (x1 & 3u))); }
        let b = (vec4u(v) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u);
        m = max(m, max(max(b.x, b.y), max(b.z, b.w)));
      }
    }
  }
  BR[(g.z * U.by + g.y) * U.bx + g.x] = m;
}
