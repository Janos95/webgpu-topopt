// Solver kernel family 'brickdil': D = the material bricks M (and the load's bricks) grown by `rings` bricks in every
// direction: the active set. DU = D or DLAST, the active set of the last state step.
#include "solver/inc/bricks.wgsl"
@group(0) @binding(0) var<uniform> P: BrickU;
@group(0) @binding(1) var<storage, read> M: array<u32>;
@group(0) @binding(2) var<storage, read_write> D: array<u32>;
@group(0) @binding(3) var<storage, read_write> DU: array<u32>;
@group(0) @binding(4) var<storage, read> DLAST: array<u32>;

fn rowWord(wx: i32, by: i32, bz: i32) -> u32 {
  if (wx < 0 || wx >= i32(P.wpr) || by < 0 || by >= i32(P.nby) || bz < 0 || bz >= i32(P.nbz)) { return 0u; }
  var w = M[(u32(bz) * P.nby + u32(by)) * P.wpr + u32(wx)];
  if (P.lon != 0u && u32(by) >= P.ly0 && u32(by) <= P.ly1 && u32(bz) >= P.lz0 && u32(bz) <= P.lz1) {
    let lo = i32(P.lx0) - wx * 32; let hi = i32(P.lx1) - wx * 32;
    if (hi >= 0 && lo < 32) {
      let a = u32(max(lo, 0)); let b = u32(min(hi, 31));
      let width = b - a + 1u;
      w |= select((1u << width) - 1u, 0xffffffffu, width >= 32u) << a;
    }
  }
  return w;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let i = gid.y * nwg.x * 64u + gid.x;
  if (i >= P.wpr * P.nby * P.nbz) { return; }
  let wx = i32(i % P.wpr); let by = i32((i / P.wpr) % P.nby); let bz = i32(i / (P.wpr * P.nby));
  let R = i32(P.rings);
  var acc = 0u;
  for (var dz = -R; dz <= R; dz++) {
    for (var dy = -R; dy <= R; dy++) {
      let c = rowWord(wx, by + dy, bz + dz);
      let l = rowWord(wx - 1, by + dy, bz + dz);
      let r = rowWord(wx + 1, by + dy, bz + dz);
      acc |= c;
      for (var s = 1u; s <= P.rings; s++) { acc |= (c << s) | (c >> s) | (l >> (32u - s)) | (r << (32u - s)); }
    }
  }
  let nLast = P.nbx - u32(wx) * 32u;   // bricks in this word
  if (nLast < 32u) { acc &= (1u << nLast) - 1u; }
  D[i] = acc;
  DU[i] = acc | DLAST[i];
}
