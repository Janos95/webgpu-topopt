// Solver kernel family 'ndot'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nny: u32, nnz: u32, stride: u32, nPlane: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> A: array<u32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> PART: array<vec4f>;
@group(0) @binding(4) var<storage, read> S: array<f32>;
var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nnzP = (P.nnz + 1u) >> 1u;
  let sliceXY = P.stride * P.nny;
  let nPlaneP = sliceXY * nnzP;
  let nTotP = 3u * nPlaneP;
  let chunk = ((nTotP + nw.x - 1u) / nw.x + 255u) & (~255u);
  let i0 = wid.x * chunk;
  let i1 = min(i0 + chunk, nTotP);
  let invScA = 1.0 / max(S[170u], 1e-30);
  var acc = 0.0;
  for (var i = i0 + lid; i < i1; i += 256u) {
    let comp = i / nPlaneP;
    let rem = i - comp * nPlaneP;
    let zp = rem / sliceXY;
    let xy = rem - zp * sliceXY;
    let z0 = 2u * zp;
    let has1 = (z0 + 1u < P.nnz);
    let fIdx0 = comp * P.nPlane + z0 * sliceXY + xy;
    let av = unpack2x16float(A[i]) * invScA;
    let bv = vec2f(B[fIdx0], select(0.0, B[fIdx0 + sliceXY], has1));
    acc += av.x * bv.x + select(0.0, av.y * bv.y, has1);
  }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[wid.x] = vec4f(sh[0], 0.0, 0.0, 0.0); }
}
