// Solver kernel family 'padmove'. Flags: MODE (restore | save).
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };

struct PMU { ox0: u32, ox1: u32, oy0: u32, oy1: u32, oz0: u32, oz1: u32, oen: u32, op: u32,
             nx0: u32, nx1: u32, ny0: u32, ny1: u32, nz0: u32, nz1: u32, nen: u32, np: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> SAVE: array<f32>;
@group(0) @binding(9) var<uniform> PM: PMU;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let j = g.x + g.y * nw.x * 256u;
#if MODE == restore
  let en = PM.oen; let x0 = PM.ox0; let x1 = PM.ox1; let y0 = PM.oy0; let y1 = PM.oy1; let z0 = PM.oz0; let z1 = PM.oz1;
#else
  let en = PM.nen; let x0 = PM.nx0; let x1 = PM.nx1; let y0 = PM.ny0; let y1 = PM.ny1; let z0 = PM.nz0; let z1 = PM.nz1;
#endif
  if (en == 0u) { return; }
  let sx = x1 - x0 + 1u; let sy = y1 - y0 + 1u; let sz = z1 - z0 + 1u;
  if (j >= sx * sy * sz) { return; }
  let ex = x0 + j % sx; let ey = y0 + (j / sx) % sy; let ez = z0 + j / (sx * sy);
  let i = (ez * P.ney + ey) * P.nex + ex;
#if MODE == restore
  PHI[i] = SAVE[j];
#else
  SAVE[j] = PHI[i]; PHI[i] = 1.0;
#endif
}
