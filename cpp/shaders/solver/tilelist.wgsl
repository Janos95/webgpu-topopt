// Solver kernel family 'tilelist': the tiles of one kernel tiling that touch an active brick (FLAGS, from
// tileflag.wgsl), as an ascending list. One workgroup: every thread counts and then writes a run of the tiles.
// LIST (r32uint, 256 texels per row): texel 0 = number of active tiles, texels 1..3 = tiles per axis, then the ids.
// COUNTS[slot] = number of active tiles.
struct TileU {
  ntx: u32, nty: u32, ntz: u32, slot: u32,
  sx: i32, sy: i32, sz: i32, p0: u32,
  ox: i32, oy: i32, oz: i32, p1: u32,
  h0x: i32, h0y: i32, h0z: i32, p2: u32,
  h1x: i32, h1y: i32, h1z: i32, p3: u32,
};
@group(0) @binding(0) var<uniform> T: TileU;
@group(0) @binding(3) var<storage, read> FLAGS: array<u32>;
@group(0) @binding(4) var<storage, read_write> COUNTS: array<u32>;
@group(0) @binding(5) var LIST: texture_storage_2d<r32uint, write>;
var<workgroup> cnt: array<u32, 256>;

fn put(i: u32, v: u32) { textureStore(LIST, vec2u(i & 255u, i >> 8u), vec4u(v, 0u, 0u, 0u)); }

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let nt = T.ntx * T.nty * T.ntz;
  let chunk = (nt + 255u) / 256u;
  let t0 = lid * chunk; let t1 = min(t0 + chunk, nt);
  var n = 0u;
  for (var t = t0; t < t1; t++) { n += FLAGS[t]; }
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
    COUNTS[9] = 0u;  // a new active set: the gradient pass runs every workgroup once (gradbx.wgsl)
  }
}
