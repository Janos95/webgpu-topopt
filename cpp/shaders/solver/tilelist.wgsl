// Solver kernel family 'tilelist': the tiles of one kernel tiling that touch an active brick, as an ascending list.
// Tile (tx, ty, tz) covers the nodes [t * size + origin - halo0, t * size + origin + size - 1 + halo1] per axis.
// LIST (r32uint, 256 texels per row): texel 0 = number of active tiles, texels 1..3 = tiles per axis, then the ids.
// FLAGS[t] = 1 for active tiles. COUNTS[slot] = number of active tiles.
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
@group(0) @binding(4) var<storage, read_write> COUNTS: array<u32>;
@group(0) @binding(5) var LIST: texture_storage_2d<r32uint, write>;
var<workgroup> cnt: array<u32, 256>;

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
fn put(i: u32, v: u32) { textureStore(LIST, vec2u(i & 255u, i >> 8u), vec4u(v, 0u, 0u, 0u)); }

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let nt = T.ntx * T.nty * T.ntz;
  let chunk = (nt + 255u) / 256u;
  let t0 = lid * chunk; let t1 = min(t0 + chunk, nt);
  var n = 0u;
  for (var t = t0; t < t1; t++) {
    let a = tileActive(t);
    FLAGS[t] = select(0u, 1u, a);
    n += select(0u, 1u, a);
  }
  cnt[lid] = n;
  workgroupBarrier();
  var off = 0u;
  for (var j = 0u; j < lid; j++) { off += cnt[j]; }
  for (var t = t0; t < t1; t++) {
    if (FLAGS[t] != 0u) { put(4u + off, t); off++; }
  }
  if (lid == 255u) {
    put(0u, off); put(1u, T.ntx); put(2u, T.nty); put(3u, T.ntz);
    COUNTS[T.slot] = off;
  }
}
