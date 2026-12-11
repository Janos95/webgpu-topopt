// Solver kernel family 'csolve'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct CoarseU {
  nex: u32, ney: u32, nez: u32, n: u32,
  nnx: u32, nny: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: CoarseU;
@group(0) @binding(1) var<storage, read> L: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> X: array<f32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
var<workgroup> y: array<f32, 1024>;

fn dofInfo(i: u32) -> vec2u {
  let node = i / 3u;
  let d = i % 3u;
  let ix = node % P.nnx;
  let iy = (node / P.nnx) % P.nny;
  let iz = node / (P.nnx * P.nny);
  let soa = (iz * P.nny + iy) * P.stride + ix + d * P.nPlane;
  let ms = (P.nnx + 7u) >> 3u;
  let w = MASK[(iz * P.nny + iy) * ms + (ix >> 3u)];
  let bit = ((w >> ((ix & 7u) * 4u)) >> d) & 1u;
  return vec2u(soa, bit);
}

@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = P.n;
  for (var i = lid; i < n; i += 128u) {
    let info = dofInfo(i);
    y[i] = B[info.x] * f32(info.y);
  }
  workgroupBarrier();
  for (var k = 0u; k < n; k++) {
    let kd = k * (k + 1u) / 2u + k;
    if (lid == 0u) { y[k] /= L[kd]; }
    workgroupBarrier();
    let yk = y[k];
    for (var i = k + 1u + lid; i < n; i += 128u) {
      y[i] -= L[i * (i + 1u) / 2u + k] * yk;
    }
    workgroupBarrier();
  }
  for (var kk = 0u; kk < n; kk++) {
    let k = n - 1u - kk;
    let ro = k * (k + 1u) / 2u;
    if (lid == 0u) { y[k] /= L[ro + k]; }
    workgroupBarrier();
    let yk = y[k];
    for (var i = lid; i < k; i += 128u) {
      y[i] -= L[ro + i] * yk;
    }
    workgroupBarrier();
  }
  for (var i = lid; i < n; i += 128u) {
    let info = dofInfo(i);
    X[info.x] = y[i] * f32(info.y);
  }
}
