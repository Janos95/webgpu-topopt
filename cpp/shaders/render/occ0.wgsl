// Transmittance pyramid, level 0 (2-cell voxels) from the display volume bytes. A voxel of level l covers
// (2^(l+1))^3 cells and stores, per axis, the fraction of light that crosses it along that axis: the product of the
// cell transmittances exp(-sigma phi^power) along the axis, averaged over the columns of the voxel. Averaging across
// and multiplying along keeps both limits right: uniform haze attenuates exponentially with the path length, and an
// opaque sheet that covers half of the voxel's cross-section blocks half of the light whatever its thickness. Values
// are dithered to 8 bits (unbiased for thin haze). The alpha channel holds the mean phi of the voxel (source of the
// smooth normals, see nt.wgsl).
#include "render/prep_head.wgsl"
#include "render/hash1.wgsl"
@group(0) @binding(1) var<storage, read> V: array<u32>;
@group(0) @binding(2) var D: texture_storage_3d<rgba8unorm, write>;
struct O { sigma: f32, power: f32, a: f32, b: f32 };
@group(0) @binding(3) var<uniform> Q: O;
fn cells(x: u32, y: u32, z: u32) -> vec4f { // phi of the 4 cells of word x in row (y, z)
  let w = V[(min(z, U.nz - 1u) * U.ny + min(y, U.ny - 1u)) * U.rowWords + x];
  return vec4f((vec4u(w) >> vec4u(0u, 8u, 16u, 24u)) & vec4u(255u)) / 255.0;
}
fn tr(ph: vec4f) -> vec4f { return exp(-Q.sigma * pow(ph, vec4f(Q.power))); } // transmittance of a cell
@compute @workgroup_size(8, 8, 4)
fn main(@builtin(global_invocation_id) g: vec3u) { // one word in x (two voxels), one voxel in y and z
  if (g.x * 4u >= U.nx || g.y * 2u >= U.ny || g.z * 2u >= U.nz) { return; }
  let pa = cells(g.x, 2u * g.y, 2u * g.z); let pb = cells(g.x, 2u * g.y + 1u, 2u * g.z);
  let pc = cells(g.x, 2u * g.y, 2u * g.z + 1u); let pe = cells(g.x, 2u * g.y + 1u, 2u * g.z + 1u);
  let a = tr(pa); let b = tr(pb); let c = tr(pc); let e = tr(pe);
  let tx = 0.25 * (a.xz * a.yw + b.xz * b.yw + c.xz * c.yw + e.xz * e.yw);
  let ab = a * b; let ce = c * e; let ty = 0.25 * (ab.xz + ab.yw + ce.xz + ce.yw);
  let ac = a * c; let be = b * e; let tz = 0.25 * (ac.xz + ac.yw + be.xz + be.yw);
  let ps = pa + pb + pc + pe; let mean = 0.125 * (ps.xz + ps.yw);
  for (var k = 0u; k < 2u; k++) {
    let x = 2u * g.x + k;
    textureStore(D, vec3i(vec3u(x, g.y, g.z)), vec4f(q8(vec3f(tx[k], ty[k], tz[k]), hash3(x, g.y, g.z)).rgb, mean[k]));
  }
}
