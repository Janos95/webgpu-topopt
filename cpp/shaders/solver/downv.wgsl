// Solver kernel family 'downv': the nodal displacement of a grid of twice the resolution at this grid's nodes (they
// coincide with every second fine node); fixed directions get zero.
struct U {
  nnx: u32, nny: u32, nnz: u32, stride: u32,
  nPlane: u32, nnyF: u32, strideF: u32, nPlaneF: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> VF: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<f32>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = g.x; let y = g.y; let z = g.z;
  if (x >= P.nnx) { return; }
  let f = (2u * z * P.nnyF + 2u * y) * P.strideF + 2u * x;
  let v = vec3f(VF[f], VF[f + P.nPlaneF], VF[f + 2u * P.nPlaneF]);
  let w = MASK[(z * P.nny + y) * ((P.nnx + 7u) >> 3u) + (x >> 3u)];
  let b = (w >> ((x & 7u) * 4u)) & 7u;
  let m = vec3f(f32(b & 1u), f32((b >> 1u) & 1u), f32((b >> 2u) & 1u));
  let i = (z * P.nny + y) * P.stride + x;
  V[i] = v.x * m.x; V[i + P.nPlane] = v.y * m.y; V[i + 2u * P.nPlane] = v.z * m.z;
}
