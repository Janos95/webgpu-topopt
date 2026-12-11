// Display blur + quantize: phi (f32 per cell) -> display volume bytes (4 cells per u32), floor(255 v + dither);
// exact 0 and 1 stay exact.
// BLUR: one round of the [1 2 1]/4 kernel along x, then y, then z with replicated edges, in the same order and with
// the same arithmetic as three separable passes, but in one pass: an invocation covers 4 cells in x, 4 rows in y and
// 8 layers in z and slides along z, keeping the last three xy-blurred layers (2.8 loads per cell instead of 13.5 for
// a plain 27-tap stencil; measured 0.28 ms vs 1.39 ms at 512x256x256).
#include "render/prep_head.wgsl"
#include "render/hash4.wgsl"
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read_write> V: array<u32>;
#if !BLUR
@compute @workgroup_size(4, 8, 8)
fn main(@builtin(global_invocation_id) g: vec3u) {
  if (g.x * 4u >= U.nx || g.y >= U.ny || g.z >= U.nz) { return; }
  let x0 = i32(g.x * 4u); let yc = i32(g.y); let zc = i32(g.z);
  let b = (g.z * U.ny + g.y) * U.nx + g.x * 4u;
  let v = vec4f(A[b], A[b + 1u], A[b + 2u], A[b + 3u]);
  #include "render/pack_store.wgsl"
}
#else
fn xrow(x0: i32, y: i32, z: i32) -> vec4f { // x-blurred values of cells x0..x0+3 in row (y, z)
  let b = (u32(clamp(z, 0, i32(U.nz) - 1)) * U.ny + u32(clamp(y, 0, i32(U.ny) - 1))) * U.nx;
  let i = b + u32(x0);
  let c = vec4f(A[i], A[i + 1u], A[i + 2u], A[i + 3u]);
  let m = vec4f(A[b + u32(max(x0 - 1, 0))], c.xyz);
  let p = vec4f(c.yzw, A[b + u32(min(x0 + 4, i32(U.nx) - 1))]);
  return 0.25 * m + 0.5 * c + 0.25 * p;
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) g: vec3u) {
  let x0 = i32(g.x * 4u); let y0 = i32(g.y * 4u); let z0 = i32(g.z * 8u);
  if (x0 >= i32(U.nx) || y0 >= i32(U.ny) || z0 >= i32(U.nz)) { return; }
  var a: array<vec4f, 4>; var b: array<vec4f, 4>; var c: array<vec4f, 4>; // xy-blurred layers z-1, z, z+1
  for (var l = -1; l <= 8; l++) {
    let z = z0 + l;
    var r: array<vec4f, 6>;
    for (var j = 0; j < 6; j++) { r[j] = xrow(x0, y0 + j - 1, z); }
    for (var j = 0; j < 4; j++) { a[j] = b[j]; b[j] = c[j]; c[j] = 0.25 * r[j] + 0.5 * r[j + 1] + 0.25 * r[j + 2]; }
    let zc = z - 1;
    if (l >= 1 && zc < i32(U.nz)) {
      for (var j = 0; j < 4; j++) {
        let yc = y0 + j;
        if (yc < i32(U.ny)) {
          let v = 0.25 * a[j] + 0.5 * b[j] + 0.25 * c[j];
          #include "render/pack_store.wgsl"
        }
      }
    }
  }
}
#endif
