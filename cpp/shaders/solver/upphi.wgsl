// Solver kernel family 'upphi'. Flags: MODE (const | linear).
// The design of a grid of half the resolution on this grid: const = every coarse cell as its eight fine cells (what
// is shown while the coarse grid runs the opening), linear = trilinear between the coarse cell centres (the start
// design of the fine grid), sharp / sharpv = the same with the interfaces narrowed to the fine grid's width.
struct U { nx: u32, ny: u32, nz: u32, n: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHIC: array<f32>;
@group(0) @binding(2) var<storage, read_write> PHI: array<f32>;

fn at(x: i32, y: i32, z: i32) -> f32 {
  let cx = u32(clamp(x, 0, i32(P.nx >> 1u) - 1)); let cy = u32(clamp(y, 0, i32(P.ny >> 1u) - 1)); let cz = u32(clamp(z, 0, i32(P.nz >> 1u) - 1));
  return PHIC[(cz * (P.ny >> 1u) + cy) * (P.nx >> 1u) + cx];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= P.n) { return; }
  let x = i32(i % P.nx); let y = i32((i / P.nx) % P.ny); let z = i32(i / (P.nx * P.ny));
#if MODE == const
  PHI[i] = at(x >> 1u, y >> 1u, z >> 1u);
#else
  // the fine cell centre lies a quarter of a coarse cell from its parent's centre, towards the neighbour on its side
  let bx = x >> 1u; let by = y >> 1u; let bz = z >> 1u;
  let sx = select(-1, 1, (x & 1) == 1); let sy = select(-1, 1, (y & 1) == 1); let sz = select(-1, 1, (z & 1) == 1);
  let a00 = 0.75 * at(bx, by, bz) + 0.25 * at(bx + sx, by, bz);
  let a10 = 0.75 * at(bx, by + sy, bz) + 0.25 * at(bx + sx, by + sy, bz);
  let a01 = 0.75 * at(bx, by, bz + sz) + 0.25 * at(bx + sx, by, bz + sz);
  let a11 = 0.75 * at(bx, by + sy, bz + sz) + 0.25 * at(bx + sx, by + sy, bz + sz);
  let p = 0.75 * (0.75 * a00 + 0.25 * a10) + 0.25 * (0.75 * a01 + 0.25 * a11);
#endif
#if MODE == linear
  PHI[i] = p;
#endif
#if MODE == sharp || MODE == sharpv
  // An interface of the coarse grid is twice as wide in fine cells as the fine grid's own. Its equilibrium profile is
  // logistic, p = 1 / (1 + exp(-s / w)); the same interface at half the width is p^2 / (p^2 + k (1 - p)^2):
  // k = 1 keeps the position of the level p = 1/2 (sharp), k = e keeps the integral of p^2 across the interface,
  // i.e. the material and the stiffness of the member (sharpv). Values outside 0..1 are left as they are.
  let q = 1.0 - p;
  PHI[i] = select(p, p * p / (p * p + ${SHARP_K} * q * q), p > 0.0 && p < 1.0);
#endif
}
