// Solver kernel 'naxpy_0_1_170_169_170'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct U {
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
  sNum: u32, sDen: u32, sgn: f32, p0: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> X: array<u32>;

fn pack2f16(a: f32, b: f32, sc: f32) -> u32 {
  return pack2x16float(clamp(vec2f(a, b) * sc, vec2f(-65504.0), vec2f(65504.0)));
}
fn pack2f16v(v: vec2f, sc: f32) -> u32 {
  return pack2x16float(clamp(v * sc, vec2f(-65504.0), vec2f(65504.0)));
}
fn pow2ScaleFromMax(tgt: f32, maxVal: f32, prevSc: f32) -> f32 {
  if (maxVal <= 1e-30) { return prevSc; }
  let raw = clamp(tgt / maxVal, 1e-16, 1e16);
  return bitcast<f32>(bitcast<u32>(raw) & 0x7f800000u);
}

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

  let invScX = 1.0 / max(S[170u], 1e-30);
  for (var i = wid.x * 256u + lid; i < nTotP; i += step) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
    let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;
    let yv = vec2f(Y[fIdx0], select(0.0, Y[fIdx0 + sliceXY], has1));
    let xv = unpack2x16float(X[i]) * invScX;
    let ov = yv + c * xv;
    Y[fIdx0] = ov.x; if (has1) { Y[fIdx0 + sliceXY] = ov.y; }
  }
}
