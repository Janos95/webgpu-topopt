// Solver kernel family 'tileflag': FLAGS[t] = 1 for the tiles of one kernel tiling that touch an active brick, one
// thread per tile (tilelist.wgsl then lists them). Flag DIRTY: a tile that does not touch one gets 2 instead of 0
// unless it was 0 before (tilemark.wgsl has the meaning).
// Tile (tx, ty, tz) covers the nodes [t * size + origin - halo0, t * size + origin + size - 1 + halo1] per axis.
#include "solver/inc/bricks.wgsl"
struct TileU {
  ntx: u32, nty: u32, ntz: u32, slot: u32,
  sx: i32, sy: i32, sz: i32, p0: u32,
  ox: i32, oy: i32, oz: i32, p1: u32,
  h0x: i32, h0y: i32, h0z: i32, p2: u32,
  h1x: i32, h1y: i32, h1z: i32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: BrickU;
@group(0) @binding(1) var<uniform> T: TileU;
@group(0) @binding(2) var<storage, read> D: array<u32>;
@group(0) @binding(3) var<storage, read_write> FLAGS: array<u32>;

fn brickRange(t: u32, s: i32, o: i32, h0: i32, h1: i32, nn: u32, ne: u32) -> vec2u {
  let lo = clamp(i32(t) * s + o - h0, 0, i32(nn) - 1);
  let hi = clamp(i32(t) * s + o + s - 1 + h1, 0, i32(nn) - 1);
  return vec2u(min(u32(lo), ne - 1u) >> 2u, min(u32(hi), ne - 1u) >> 2u);
}
fn tileActive(t: u32) -> bool {
  let tx = t % T.ntx; let ty = (t / T.ntx) % T.nty; let tz = t / (T.ntx * T.nty);
  let rx = brickRange(tx, T.sx, T.ox, T.h0x, T.h1x, P.nnx, P.nex);
  let ry = brickRange(ty, T.sy, T.oy, T.h0y, T.h1y, P.nny, P.ney);
  let rz = brickRange(tz, T.sz, T.oz, T.h0z, T.h1z, P.nnz, P.nez);
  let w0 = rx.x >> 5u; let w1 = rx.y >> 5u;
  for (var bz = rz.x; bz <= rz.y; bz++) {
    for (var by = ry.x; by <= ry.y; by++) {
      let row = (bz * P.nby + by) * P.wpr;
      for (var w = w0; w <= w1; w++) {
        let a = select(0u, rx.x & 31u, w == w0);
        let b = select(31u, rx.y & 31u, w == w1);
        let width = b - a + 1u;
        let m = select((1u << width) - 1u, 0xffffffffu, width >= 32u) << a;
        if ((D[row + w] & m) != 0u) { return true; }
      }
    }
  }
  return false;
}
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let t = g.x + g.y * nw.x * 256u;
#if DIRTY
  if (t < T.ntx * T.nty * T.ntz) { FLAGS[t] = select(select(0u, 2u, FLAGS[t] != 0u), 1u, tileActive(t)); }
#else
  if (t < T.ntx * T.nty * T.ntz) { FLAGS[t] = select(0u, 1u, tileActive(t)); }
#endif
}
