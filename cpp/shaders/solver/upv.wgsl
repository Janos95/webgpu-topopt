// Solver kernel family 'upv': the nodal displacement of a grid of half the resolution, interpolated trilinearly to
// this grid's nodes (three padded planes each); fixed directions get zero.
struct U {
  nnx: u32, nny: u32, nnz: u32, stride: u32,
  nPlane: u32, nnyC: u32, strideC: u32, nPlaneC: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> VC: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<f32>;
@group(0) @binding(3) var<storage, read> MASK: array<u32>;

fn at(cx: u32, cy: u32, cz: u32) -> vec3f {
  let i = (cz * P.nnyC + cy) * P.strideC + cx;
  return vec3f(VC[i], VC[i + P.nPlaneC], VC[i + 2u * P.nPlaneC]);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let x = g.x; let y = g.y; let z = g.z;
  if (x >= P.nnx) { return; }
  let x0 = x >> 1u; let y0 = y >> 1u; let z0 = z >> 1u;
  let x1 = x0 + (x & 1u); let y1 = y0 + (y & 1u); let z1 = z0 + (z & 1u);
  let v = 0.125 * (at(x0, y0, z0) + at(x1, y0, z0) + at(x0, y1, z0) + at(x1, y1, z0) + at(x0, y0, z1) + at(x1, y0, z1) + at(x0, y1, z1) + at(x1, y1, z1));
  let w = MASK[(z * P.nny + y) * ((P.nnx + 7u) >> 3u) + (x >> 3u)];
  let b = (w >> ((x & 7u) * 4u)) & 7u;
  let m = vec3f(f32(b & 1u), f32((b >> 1u) & 1u), f32((b >> 2u) & 1u));
  let i = (z * P.nny + y) * P.stride + x;
  V[i] = v.x * m.x; V[i + P.nPlane] = v.y * m.y; V[i + 2u * P.nPlane] = v.z * m.z;
}
