// Solver kernel family 'naxpby'. Flags: MODE (axpy | xpby), F16_Y.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U {
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sNum: u32, sDen: u32, sgn: f32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
#if !F16_Y
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
#else
@group(0) @binding(2) var<storage, read_write> Y: array<u32>;
#endif
@group(0) @binding(3) var<storage, read> X: array<u32>;
#include "solver/inc/f16.wgsl"

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let num = S[P.sNum];
  let den = S[P.sDen];
  var c = 0.0;
  if (abs(den) > 1e-35) {
    let k = P.sgn * (num / den);
    if (abs(k) < 3.0e38) { c = k; }
  }
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let step = nw.x * 256u;
#if !F16_Y
  let invScX = 1.0 / max(S[170u], 1e-30);
#else
  let invScYin = 1.0 / max(S[170u], 1e-30); let scYout = S[169u];
  let invScX = 1.0 / max(S[169u], 1e-30);
#endif
  for (var i = wid.x * 256u + lid; i < nTotP; i += step) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
#if !F16_Y
    let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;
    let yv = vec2f(Y[fIdx0], select(0.0, Y[fIdx0 + sliceXY], has1));
#else
    let yv = unpack2x16float(Y[i]) * invScYin;
#endif
    let xv = unpack2x16float(X[i]) * invScX;
#if !F16_Y
    let ov = yv + c * xv;
    Y[fIdx0] = ov.x; if (has1) { Y[fIdx0 + sliceXY] = ov.y; }
#else
    let ov = xv + c * yv;
    Y[i] = pack2f16(ov.x, select(0.0, ov.y, has1), scYout);
#endif
  }
}
