// Solver kernel family 'downphi'. Flags: MASK (0 | 1 | 2).
// The design of a grid of twice the resolution on this grid: every cell the mean of its eight fine cells. Where the
// fine grid holds prescribed material (MASK 1: the load pad, a box; MASK 2: the region mask), the mean is taken over
// the design that the prescribed material covers (the fine grid's saved values), so that this grid starts from the
// free design and imposes its own pad or regions on it.
struct U { nx: u32, ny: u32, nz: u32, n: u32 };  // this (the coarse) grid
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHIF: array<f32>;
@group(0) @binding(2) var<storage, read_write> PHI: array<f32>;
#if MASK == 1
struct PadU { x0: u32, x1: u32, y0: u32, y1: u32, z0: u32, z1: u32, en: u32, p0: u32 };
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(8) var<uniform> PAD: PadU;
#endif
#if MASK == 2
@group(0) @binding(3) var<storage, read> SAVE: array<f32>;
@group(0) @binding(8) var<storage, read> REG: array<u32>;
#endif

fn fineAt(x: u32, y: u32, z: u32) -> f32 {
  let fnx = 2u * P.nx; let fny = 2u * P.ny;
  let idx = (z * fny + y) * fnx + x;
#if MASK == 1
  if (PAD.en != 0u && x >= PAD.x0 && x <= PAD.x1 && y >= PAD.y0 && y <= PAD.y1 && z >= PAD.z0 && z <= PAD.z1) {
    let sx = PAD.x1 - PAD.x0 + 1u; let sy = PAD.y1 - PAD.y0 + 1u;
    return SAVE[(x - PAD.x0) + ((y - PAD.y0) + (z - PAD.z0) * sy) * sx];
  }
#endif
#if MASK == 2
  if (((REG[idx >> 4u] >> ((idx & 15u) * 2u)) & 3u) != 0u) { return SAVE[idx]; }
#endif
  return PHIF[idx];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * 256u;
  if (i >= P.n) { return; }
  let x = 2u * (i % P.nx); let y = 2u * ((i / P.nx) % P.ny); let z = 2u * (i / (P.nx * P.ny));
  let s = (fineAt(x, y, z) + fineAt(x + 1u, y, z)) + (fineAt(x, y + 1u, z) + fineAt(x + 1u, y + 1u, z))
        + (fineAt(x, y, z + 1u) + fineAt(x + 1u, y, z + 1u)) + (fineAt(x, y + 1u, z + 1u) + fineAt(x + 1u, y + 1u, z + 1u));
  PHI[i] = 0.125 * s;
}
