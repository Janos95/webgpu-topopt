// Solver kernel 'soaaxpy_1'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct U { nny: u32, nnz: u32, stride: u32, nPlane: u32, sNum: u32, sDen: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<u32>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let num = S[P.sNum];
  let den = S[P.sDen];
  var alpha = 0.0;
  if (den > 0.0 && num > 0.0) {
    let k = num / den;
    if (abs(k) < 3.0e38) { alpha = k; }
  }
  if (alpha == 0.0) { return; }
  let invScX = 1.0 / max(S[169u], 1e-30);
  let aSc = alpha * invScX;
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let step = nw.x * 256u;
  for (var i = wid.x * 256u + lid; i < nTotP; i += step) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;
    let xv = unpack2x16float(X[i]);
    Y[fIdx0] += aSc * xv.x;
    if (z0 + 1u < P.nnz) { Y[fIdx0 + sliceXY] += aSc * xv.y; }
  }
}
