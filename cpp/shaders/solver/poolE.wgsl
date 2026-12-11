// Solver kernel family 'poolE'. Flags: F16_C.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct PoolU { nxc: u32, nyc: u32, nzc: u32, nc: u32 };
@group(0) @binding(0) var<uniform> P: PoolU;
@group(0) @binding(1) var<storage, read> EF: array<u32>;
#if !F16_C
@group(0) @binding(2) var<storage, read_write> EC: array<f32>;
#else
@group(0) @binding(2) var<storage, read_write> EC: array<u32>;
#endif
#include "solver/inc/f16.wgsl"

fn poolOne(cx: u32, cy: u32, cz: u32) -> f32 {
  let fx = 2u * P.nxc;
  let fy = 2u * P.nyc;
  let fxy = fx * fy;
  let base = cz * fxy + (2u * cy) * fx + 2u * cx;
  let v0 = unpack2x16float(EF[base]);
  let v1 = unpack2x16float(EF[base + 1u]);
  let v2 = unpack2x16float(EF[base + fx]);
  let v3 = unpack2x16float(EF[base + fx + 1u]);
  let s = (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);
  return (0.25 * ${E_INV_SCALE_FINE}) * s;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let id = g.x + g.y * nw.x * 256u;
#if !F16_C
  if (id >= P.nc) { return; }
#else
  let ncP = P.nc >> 1u;
  if (id >= ncP) { return; }
#endif
  let cx = id % P.nxc;
  let cy = (id / P.nxc) % P.nyc;
#if !F16_C
  let cz = id / (P.nxc * P.nyc);
  EC[id] = poolOne(cx, cy, cz);
#else
  let czp = id / (P.nxc * P.nyc);
  let e0 = poolOne(cx, cy, 2u * czp);
  let e1 = poolOne(cx, cy, 2u * czp + 1u);
  EC[id] = pack2f16(e0, e1, ${E_SCALE});
#endif
}
