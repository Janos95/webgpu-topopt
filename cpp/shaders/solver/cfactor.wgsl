// Solver kernel family 'cfactor'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct CoarseU {
  nex: u32, ney: u32, nez: u32, n: u32,
  nnx: u32, nny: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: CoarseU;
@group(0) @binding(1) var<storage, read_write> L: array<f32>;
@group(0) @binding(2) var<storage, read> EC: array<f32>;
@group(0) @binding(3) var<storage, read> K0: array<f32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
var<workgroup> maxd: f32;
var<workgroup> sing: u32;
var<workgroup> od: array<f32, 1024>;
var<workgroup> colK: array<f32, 1024>;

fn dofMask(i: u32) -> f32 {
  let node = i / 3u;
  let d = i % 3u;
  let ix = node % P.nnx;
  let iy = (node / P.nnx) % P.nny;
  let iz = node / (P.nnx * P.nny);
  let ms = (P.nnx + 7u) >> 3u;
  let w = MASK[(iz * P.nny + iy) * ms + (ix >> 3u)];
  let b = (w >> ((ix & 7u) * 4u)) & 7u;
  return f32((b >> d) & 1u);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = P.n;
  let tri = n * (n + 1u) / 2u;
  for (var t = lid; t < tri; t += 256u) { L[t] = 0.0; }
  storageBarrier(); workgroupBarrier();
  let nex = i32(P.nex); let ney = i32(P.ney); let nez = i32(P.nez);
  let nnx = P.nnx; let nny = P.nny;
  for (var i = lid; i < n; i += 256u) {
    if (dofMask(i) < 0.5) { continue; }
    let node = i / 3u; let d = i % 3u;
    let ix = i32(node % nnx); let iy = i32((node / nnx) % nny); let iz = i32(node / (nnx * nny));
    let ro = i * (i + 1u) / 2u;
    for (var a = 0u; a < 8u; a++) {
      let ex = ix - i32(a & 1u); let ey = iy - i32((a >> 1u) & 1u); let ez = iz - i32(a >> 2u);
      if (ex < 0 || ey < 0 || ez < 0 || ex >= nex || ey >= ney || ez >= nez) { continue; }
      let e = u32((ez * ney + ey) * nex + ex);
      let Ee = EC[e];
      let n0 = (u32(ez) * nny + u32(ey)) * nnx + u32(ex);
      let row = 3u * a + d;
      for (var c = 0u; c < 24u; c++) {
        let b = c / 3u;
        let col = 3u * (n0 + (b & 1u) + ((b >> 1u) & 1u) * nnx + (b >> 2u) * nnx * nny) + (c % 3u);
        if (col <= i && dofMask(col) > 0.5) {
          L[ro + col] += Ee * K0[row * 24u + c];
        }
      }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = lid; i < n; i += 256u) { od[i] = L[i * (i + 1u) / 2u + i]; }
  workgroupBarrier();
  if (lid == 0u) {
    var m = 0.0;
    for (var i = 0u; i < n; i++) { m = max(m, od[i]); }
    maxd = m;
  }
  workgroupBarrier();
  let thr = 1e-7 * workgroupUniformLoad(&maxd);
  for (var i = lid; i < n; i += 256u) {
    let ro = i * (i + 1u) / 2u;
    if (od[i] < thr || od[i] == 0.0) {
      for (var j = 0u; j < i; j++) { L[ro + j] = 0.0; }
      L[ro + i] = 1.0;
    } else {
      for (var j = 0u; j < i; j++) {
        if (od[j] < thr || od[j] == 0.0) { L[ro + j] = 0.0; }
      }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = lid; i < n; i += 256u) { od[i] = L[i * (i + 1u) / 2u + i]; }
  workgroupBarrier();
  for (var k = 0u; k < n; k++) {
    let kd = k * (k + 1u) / 2u + k;
    if (lid == 0u) {
      let piv = L[kd];
      if (piv > 1e-4 * od[k]) { L[kd] = sqrt(piv); sing = 0u; }
      else { L[kd] = sqrt(max(od[k], 1e-12)); sing = 1u; }
    }
    storageBarrier(); workgroupBarrier();
    let dkk = L[kd];
    let dec = workgroupUniformLoad(&sing);
    for (var i = k + 1u + lid; i < n; i += 256u) {
      let idx = i * (i + 1u) / 2u + k;
      let v = select(L[idx] / dkk, 0.0, dec == 1u);
      L[idx] = v;
      colK[i] = v;
    }
    storageBarrier(); workgroupBarrier();
    let m = n - k - 1u;
    let pairs = m * (m + 1u) / 2u;
    for (var t = lid; t < pairs; t += 256u) {
      var r = u32((sqrt(8.0 * f32(t) + 1.0) - 1.0) * 0.5);
      if ((r + 1u) * (r + 2u) / 2u <= t) { r += 1u; }
      if (r * (r + 1u) / 2u > t) { r -= 1u; }
      let c = t - r * (r + 1u) / 2u;
      let i = k + 1u + r;
      let j = k + 1u + c;
      L[i * (i + 1u) / 2u + j] -= colK[i] * colK[j];
    }
    storageBarrier(); workgroupBarrier();
  }
}
