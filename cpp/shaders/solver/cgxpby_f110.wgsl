// Solver kernel 'cgxpby_f110'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
struct U {
  n: u32, sCurRZ: u32, sPrevRZ: u32, sPrevOpen: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> PBUF: array<u32>;
@group(0) @binding(3) var<storage, read> Z: array<u32>;
@group(0) @binding(4) var<storage, read> R: array<f32>;
@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;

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

var<workgroup> sh: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let prevOpen = S[P.sPrevOpen];
  let rzPrev = S[P.sPrevRZ];
  let rzCur = S[P.sCurRZ];
  var beta = 0.0;
  if (prevOpen < 0.5 && rzPrev > 0.0 && rzCur > 0.0) {
    let b = rzCur / rzPrev;
    if (b > 0.0 && b < 4.0) { beta = b; }
  }
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let invScZ = 1.0 / max(S[169u], 1e-30);
  let invScPin = 1.0 / max(S[170u], 1e-30); let scPout = S[169u];

  let chunk = ((nTotP + nw.x - 1u) / nw.x + 255u) & (~255u);
  let i0 = wid.x * chunk;
  let i1 = min(i0 + chunk, nTotP);
  var acc = 0.0;
  for (var i = i0 + lid; i < i1; i += 256u) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
    let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;
    let zv = unpack2x16float(Z[i]) * invScZ;
    var pv = zv;
    if (beta != 0.0) {
      let pin = unpack2x16float(PBUF[i]) * invScPin;
      pv = zv + beta * pin;
    }
    PBUF[i] = pack2f16(pv.x, select(0.0, pv.y, has1), scPout);
    let rv = vec2f(R[fIdx0], select(0.0, R[fIdx0 + sliceXY], has1));
    acc += pv.x * rv.x + select(0.0, pv.y * rv.y, has1);
  }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[wid.x] = vec4f(sh[0], 0.0, 0.0, 0.0); }
}
