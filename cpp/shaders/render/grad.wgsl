// rgba8 volume: a = phi byte, rgb = 128 + (B[i+2] - B[i-2]) / 2 per axis (replicated edges, as clamp-to-edge sampling
// at p +- 2 cells gives). The halving is dithered with one bit; a zero difference is stored as exactly 128.
// PAD0 (studio look): cells outside the domain count as empty instead of replicating the edge, so material that is
// cut by a domain face gets a gradient (a normal) there.
#include "render/prep_head.wgsl"
#include "render/hash4.wgsl"
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var G: texture_storage_3d<rgba8unorm, write>;
fn word(x: i32, y: i32, z: i32) -> vec4i { // the 4 cells of word x in row (y, z), row index clamped
#if PAD0
  if (y < 0 || y >= i32(U.ny) || z < 0 || z >= i32(U.nz)) { return vec4i(0); }
#endif
  let w = V[(u32(clamp(z, 0, i32(U.nz) - 1)) * U.ny + u32(clamp(y, 0, i32(U.ny) - 1))) * U.rowWords + u32(x)];
  return vec4i((vec4u(w) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u));
}
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x * 4u >= U.nx || g.y >= U.ny || g.z >= U.nz) { return; }
  let x = i32(g.x); let y = i32(g.y); let z = i32(g.z);
  let nw = i32(U.nx / 4u);
  let c = word(x, y, z);
  let l = word(max(x - 1, 0), y, z); let r = word(min(x + 1, nw - 1), y, z);
  var xm = vec4i(l.z, l.w, c.x, c.y); var xp = vec4i(c.z, c.w, r.x, r.y);
#if PAD0
  if (x == 0) { xm = vec4i(0, 0, c.x, c.y); }
  if (x == nw - 1) { xp = vec4i(c.z, c.w, 0, 0); }
#else
  if (x == 0) { xm = vec4i(c.x, c.x, c.x, c.y); }
  if (x == nw - 1) { xp = vec4i(c.z, c.w, c.w, c.w); }
#endif
  let dx = xp - xm;
  let dy = word(x, y + 2, z) - word(x, y - 2, z);
  let dz = word(x, y, z + 2) - word(x, y, z - 2);
  let h = hash4(vec4u(g.x * 4u) + vec4u(0u, 1u, 2u, 3u), g.y, g.z);
  let ex = clamp(128 + ((dx + vec4i((h >> vec4u(29u)) & vec4u(1u))) >> vec4u(1u)), vec4i(0), vec4i(255));
  let ey = clamp(128 + ((dy + vec4i((h >> vec4u(30u)) & vec4u(1u))) >> vec4u(1u)), vec4i(0), vec4i(255));
  let ez = clamp(128 + ((dz + vec4i(h >> vec4u(31u))) >> vec4u(1u)), vec4i(0), vec4i(255));
  for (var k = 0; k < 4; k++) {
    textureStore(G, vec3i(x * 4 + k, y, z), vec4f(f32(ex[k]), f32(ey[k]), f32(ez[k]), f32(c[k])) / 255.0);
  }
}
