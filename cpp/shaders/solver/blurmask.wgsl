// Solver kernel family 'blurmask': which workgroups of a smoothing pass (blur.wgsl with TMASK) can be left out in an
// update whose design step runs on the active design tiles only (SolverParams::sparseBlurMask).
// One thread per workgroup of the pass. The cells of workgroup w are the box [w * c, w * c + c - 1] per axis;
// SKIP[w] = 1 when no active design tile lies within (mx, my, mz) cells of that box.
// The margins: the smoothing is six passes of radius 5 (x, y, z, x, y, z), of which the first runs with the gradient
// on the whole grid, and the design step reads the direction one cell beyond its tiles. So the step depends on the
// last pass (z) within 1 cell of the active tiles, hence on the fifth (y) within (1, 1, 6), on the fourth (x) within
// (1, 6, 6), on the third (z) within (6, 6, 6) and on the second (y) within (6, 6, 11) cells: a workgroup of a pass
// that has no active tile within the pass's margin writes nothing that reaches the step.
struct MaskU {
  gx: u32, gy: u32, gz: u32, mx: u32,       // workgroups of the pass; margin along x
  cx: u32, cy: u32, cz: u32, my: u32,       // cells per workgroup
  ntx: u32, nty: u32, ntz: u32, mz: u32,    // design tiles
  sx: u32, sy: u32, sz: u32, p2: u32,       // cells per design tile
  nex: u32, ney: u32, nez: u32, p3: u32,
};
@group(0) @binding(0) var<uniform> P: MaskU;
@group(0) @binding(1) var<storage, read> FLAGS: array<u32>;
@group(0) @binding(2) var<storage, read_write> SKIP: array<u32>;

// the design tiles that the cells [w * c - m, w * c + c - 1 + m] touch
fn tiles(w: u32, c: u32, m: u32, ne: u32, s: u32, nt: u32) -> vec2u {
  let lo = u32(max(i32(w * c) - i32(m), 0));
  let hi = min(w * c + c - 1u + m, ne - 1u);
  return vec2u(min(lo / s, nt - 1u), min(hi / s, nt - 1u));
}

// the same for the cells [c0 - m, c0 + len - 1 + m]
fn tilesAt(c0: u32, len: u32, m: u32, ne: u32, s: u32, nt: u32) -> vec2u {
  let lo = u32(max(i32(c0) - i32(m), 0));
  let hi = min(c0 + len - 1u + m, ne - 1u);
  return vec2u(min(lo / s, nt - 1u), min(hi / s, nt - 1u));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= P.gx * P.gy * P.gz) { return; }
  let wx = i % P.gx; let wy = (i / P.gx) % P.gy; let wz = i / (P.gx * P.gy);
#if BITS
  // Flag BITS: SKIP[w] holds one bit per part of the workgroup's box that IS needed (0: none of it); the box is cut
  // into (P.p2 & 255) x (P.p2 >> 8 & 255) x (P.p2 >> 16) equal parts along x, y, z, bit = (pz * ny + py) * nx + px.
  let ns = vec3u(P.p2 & 255u, (P.p2 >> 8u) & 255u, (P.p2 >> 16u) & 255u);
  let cs = vec3u(P.cx, P.cy, P.cz) / ns;
  var bits = 0u;
  for (var pz = 0u; pz < ns.z; pz++) {
    let rz = tilesAt(wz * P.cz + pz * cs.z, cs.z, P.mz, P.nez, P.sz, P.ntz);
    for (var py = 0u; py < ns.y; py++) {
      let ry = tilesAt(wy * P.cy + py * cs.y, cs.y, P.my, P.ney, P.sy, P.nty);
      for (var px = 0u; px < ns.x; px++) {
        let rx = tilesAt(wx * P.cx + px * cs.x, cs.x, P.mx, P.nex, P.sx, P.ntx);
        var hit = 0u;
        for (var tz = rz.x; tz <= rz.y; tz++) {
          for (var ty = ry.x; ty <= ry.y; ty++) {
            let row = (tz * P.nty + ty) * P.ntx;
            for (var tx = rx.x; tx <= rx.y; tx++) { hit |= FLAGS[row + tx]; }
          }
        }
        if (hit != 0u) { bits |= 1u << ((pz * ns.y + py) * ns.x + px); }
      }
    }
  }
  SKIP[i] = bits;
#else
  let rx = tiles(wx, P.cx, P.mx, P.nex, P.sx, P.ntx);
  let ry = tiles(wy, P.cy, P.my, P.ney, P.sy, P.nty);
  let rz = tiles(wz, P.cz, P.mz, P.nez, P.sz, P.ntz);
  var hit = 0u;
  for (var tz = rz.x; tz <= rz.y; tz++) {
    for (var ty = ry.x; ty <= ry.y; ty++) {
      let row = (tz * P.nty + ty) * P.ntx;
      for (var tx = rx.x; tx <= rx.y; tx++) { hit |= FLAGS[row + tx]; }
    }
  }
  SKIP[i] = select(1u, 0u, hit != 0u);
#endif
}
