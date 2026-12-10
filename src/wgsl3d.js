// WGSL generators for the 3D port (trilinear hex elements, 3 dofs per node).
// Conventions
//   elements: e = (ez*ney + ey)*nex + ex ; nodes: n = (iz*nny + iy)*nnx + ix ; dofs interleaved 3n+d
//   element local node a = (a&1, (a>>1)&1, a>>2) offsets in (x, y, z)
//   operator kinds: 0 = finest (E[e] * K0), 1 = first coarse level, matrix-free Galerkin
//   (K_C = sum over the 8 children of E_child * M_child, M_c = P_c^T K0 P_c), 2 = stored element matrices (576 floats)
//   every level carries its own Dirichlet mask FR (1 = free); coarse operators are unmasked Galerkin restricted
//   to the masked coarse space.
export const WG = 256;
const GID = `let gid = g.x + g.y * nw.x * ${WG}u;`;
const MAIN = `@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u)`;

const opStruct = `struct Prm { nex: u32, ney: u32, nez: u32, color: u32, omega: f32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: Prm;`;

// element-matrix access for each operator kind: kent(e, r, c) one entry; rows3(e, a, xe) rows 3a..3a+2 times xe
function kindCode(kind) {
  if (kind === 0) return `
@group(0) @binding(5) var<storage, read> E: array<f32>;
@group(0) @binding(6) var<storage, read> K0: array<f32>;
fn kent(e: u32, r: u32, c: u32) -> f32 { return E[e] * K0[r * 24u + c]; }
fn rows3(e: u32, a: u32, xe: ptr<function, array<f32, 24>>) -> vec3f {
  var s = vec3f(0.0); let o = 72u * a;
  for (var c = 0u; c < 24u; c++) { let x = (*xe)[c]; s += x * vec3f(K0[o + c], K0[o + 24u + c], K0[o + 48u + c]); }
  return E[e] * s;
}`;
  if (kind === 1) return `
@group(0) @binding(5) var<storage, read> E: array<f32>;
@group(0) @binding(6) var<storage, read> M: array<f32>;
fn child(e: u32, c: u32) -> u32 {
  let ex = e % P.nex; let ey = (e / P.nex) % P.ney; let ez = e / (P.nex * P.ney);
  return ((2u * ez + (c >> 2u)) * (2u * P.ney) + 2u * ey + ((c >> 1u) & 1u)) * (2u * P.nex) + 2u * ex + (c & 1u);
}
fn kent(e: u32, r: u32, c: u32) -> f32 {
  var s = 0.0;
  for (var k = 0u; k < 8u; k++) { s += E[child(e, k)] * M[k * 576u + r * 24u + c]; }
  return s;
}
fn rows3(e: u32, a: u32, xe: ptr<function, array<f32, 24>>) -> vec3f {
  var s = vec3f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let o = k * 576u + 72u * a;
    var t = vec3f(0.0);
    for (var c = 0u; c < 24u; c++) { let x = (*xe)[c]; t += x * vec3f(M[o + c], M[o + 24u + c], M[o + 48u + c]); }
    s += E[child(e, k)] * t;
  }
  return s;
}`;
  return `
@group(0) @binding(5) var<storage, read> KE: array<f32>;
fn kent(e: u32, r: u32, c: u32) -> f32 { return KE[e * 576u + r * 24u + c]; }
fn rows3(e: u32, a: u32, xe: ptr<function, array<f32, 24>>) -> vec3f {
  var s = vec3f(0.0); let o = e * 576u + 72u * a;
  for (var c = 0u; c < 24u; c++) { let x = (*xe)[c]; s += x * vec3f(KE[o + c], KE[o + 24u + c], KE[o + 48u + c]); }
  return s;
}`;
}

// y = (K x) at a node; x masked by FR; displacements taken relative to each element's node 0
// (all element matrices annihilate translations) to avoid fp32 cancellation on floating parts
function applyCode() {
  return `
fn xv(n: u32) -> vec3f { let i = 3u * n; return vec3f(X[i] * FR[i], X[i + 1u] * FR[i + 1u], X[i + 2u] * FR[i + 2u]); }
fn applyNode(ix: i32, iy: i32, iz: i32) -> vec3f {
  let nex = i32(P.nex); let ney = i32(P.ney); let nez = i32(P.nez);
  let nnx = P.nex + 1u; let nny = P.ney + 1u;
  var acc = vec3f(0.0);
  for (var a = 0u; a < 8u; a++) {
    let ex = ix - i32(a & 1u); let ey = iy - i32((a >> 1u) & 1u); let ez = iz - i32(a >> 2u);
    if (ex < 0 || ey < 0 || ez < 0 || ex >= nex || ey >= ney || ez >= nez) { continue; }
    let e = u32((ez * ney + ey) * nex + ex);
    let n0 = (u32(ez) * nny + u32(ey)) * nnx + u32(ex);
    let t0 = xv(n0);
    var xe: array<f32, 24>;
    for (var b = 0u; b < 8u; b++) {
      let v = xv(n0 + (b & 1u) + ((b >> 1u) & 1u) * nnx + (b >> 2u) * nnx * nny) - t0;
      xe[3u * b] = v.x; xe[3u * b + 1u] = v.y; xe[3u * b + 2u] = v.z;
    }
    acc += rows3(e, a, &xe);
  }
  return acc;
}`;
}

// mode 'matvec': Y = A X ; 'resid': Y = B - A X (both masked)
export function opShader(kind, mode) {
  return `${opStruct}
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${mode === 'resid' ? '@group(0) @binding(3) var<storage, read> B: array<f32>;' : ''}
@group(0) @binding(7) var<storage, read> FR: array<f32>;
${kindCode(kind)}
${applyCode()}
${MAIN} {
  ${GID}
  let nnx = P.nex + 1u; let nny = P.ney + 1u;
  if (gid >= nnx * nny * (P.nez + 1u)) { return; }
  let a = applyNode(i32(gid % nnx), i32((gid / nnx) % nny), i32(gid / (nnx * nny)));
  let i = 3u * gid;
  ${mode === 'matvec'
    ? 'Y[i] = a.x * FR[i]; Y[i + 1u] = a.y * FR[i + 1u]; Y[i + 2u] = a.z * FR[i + 2u];'
    : 'Y[i] = (B[i] - a.x) * FR[i]; Y[i + 1u] = (B[i + 1u] - a.y) * FR[i + 1u]; Y[i + 2u] = (B[i + 2u] - a.z) * FR[i + 2u];'}
}`;
}

// 8-color nodal block Gauss-Seidel (nodes of one color share no element)
export function gsShader(kind) {
  return `${opStruct}
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> BI: array<f32>;
@group(0) @binding(7) var<storage, read> FR: array<f32>;
${kindCode(kind)}
${applyCode()}
${MAIN} {
  ${GID}
  let px = P.color & 1u; let py = (P.color >> 1u) & 1u; let pz = P.color >> 2u;
  let nnx = P.nex + 1u; let nny = P.ney + 1u; let nnz = P.nez + 1u;
  let ncx = (nnx - px + 1u) / 2u; let ncy = (nny - py + 1u) / 2u; let ncz = (nnz - pz + 1u) / 2u;
  if (gid >= ncx * ncy * ncz) { return; }
  let ix = px + 2u * (gid % ncx); let iy = py + 2u * ((gid / ncx) % ncy); let iz = pz + 2u * (gid / (ncx * ncy));
  let node = (iz * nny + iy) * nnx + ix;
  let a = applyNode(i32(ix), i32(iy), i32(iz));
  let i = 3u * node;
  let r = vec3f(B[i] - a.x, B[i + 1u] - a.y, B[i + 2u] - a.z);
  let o = 9u * node;
  let d = P.omega * vec3f(BI[o] * r.x + BI[o + 1u] * r.y + BI[o + 2u] * r.z,
                          BI[o + 3u] * r.x + BI[o + 4u] * r.y + BI[o + 5u] * r.z,
                          BI[o + 6u] * r.x + BI[o + 7u] * r.y + BI[o + 8u] * r.z);
  X[i] += d.x * FR[i]; X[i + 1u] += d.y * FR[i + 1u]; X[i + 2u] += d.z * FR[i + 2u];
}`;
}

// inverse of each node's 3x3 diagonal block (fixed dofs decoupled, rows/cols zeroed)
export function blockInvShader(kind) {
  return `${opStruct}
@group(0) @binding(1) var<storage, read_write> BI: array<f32>;
@group(0) @binding(7) var<storage, read> FR: array<f32>;
${kindCode(kind)}
${MAIN} {
  ${GID}
  let nnx = P.nex + 1u; let nny = P.ney + 1u;
  if (gid >= nnx * nny * (P.nez + 1u)) { return; }
  let ix = i32(gid % nnx); let iy = i32((gid / nnx) % nny); let iz = i32(gid / (nnx * nny));
  let nex = i32(P.nex); let ney = i32(P.ney); let nez = i32(P.nez);
  var m = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  for (var a = 0u; a < 8u; a++) {
    let ex = ix - i32(a & 1u); let ey = iy - i32((a >> 1u) & 1u); let ez = iz - i32(a >> 2u);
    if (ex < 0 || ey < 0 || ez < 0 || ex >= nex || ey >= ney || ez >= nez) { continue; }
    let e = u32((ez * ney + ey) * nex + ex);
    for (var r = 0u; r < 3u; r++) { for (var c = 0u; c < 3u; c++) { m[3u * r + c] += kent(e, 3u * a + r, 3u * a + c); } }
  }
  let i = 3u * gid;
  let f = vec3f(FR[i], FR[i + 1u], FR[i + 2u]);
  for (var r = 0u; r < 3u; r++) { for (var c = 0u; c < 3u; c++) {
    if (r != c) { m[3u * r + c] *= f[r] * f[c]; } else if (f[r] < 0.5) { m[3u * r + c] = 1.0; } } }
  let A = m[0]; let Bq = m[1]; let C = m[2]; let D = m[4]; let Eq = m[5]; let F = m[8];
  let c00 = D * F - Eq * Eq; let c01 = C * Eq - Bq * F; let c02 = Bq * Eq - C * D;
  let det = A * c00 + Bq * c01 + C * c02;
  var inv = array<f32, 9>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (abs(det) > 1e-9 * abs(A * D * F) && A > 0.0) {
    inv[0] = c00 / det; inv[1] = c01 / det; inv[2] = c02 / det;
    inv[3] = c01 / det; inv[4] = (A * F - C * C) / det; inv[5] = (Bq * C - A * Eq) / det;
    inv[6] = c02 / det; inv[7] = (Bq * C - A * Eq) / det; inv[8] = (A * D - Bq * Bq) / det;
  } else {
    inv[0] = select(0.0, 1.0 / A, A > 1e-30); inv[4] = select(0.0, 1.0 / D, D > 1e-30); inv[8] = select(0.0, 1.0 / F, F > 1e-30);
  }
  for (var r = 0u; r < 3u; r++) { for (var c = 0u; c < 3u; c++) { BI[9u * gid + 3u * r + c] = inv[3u * r + c] * f[r] * f[c]; } }
}`;
}

// Galerkin coarsening K_C = sum_children P_c^T K_c P_c ; one thread per (coarse element, coarse row)
// childKind 1: children are level-1 elements (matrix-free from fine E and M) ; 2: stored KF
export function coarsenShader(childKind) {
  return `
struct Prm { nexc: u32, neyc: u32, nezc: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> KC: array<f32>;
${childKind === 1 ? `
@group(0) @binding(5) var<storage, read> E: array<f32>;
@group(0) @binding(6) var<storage, read> M: array<f32>;
fn kch(ef: u32, r: u32, c: u32) -> f32 { // child (level-1 element ef on the 2x grid) entry
  let nx = 2u * P.nexc; let ny = 2u * P.neyc;
  let ex = ef % nx; let ey = (ef / nx) % ny; let ez = ef / (nx * ny);
  var s = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let f = ((2u * ez + (k >> 2u)) * (2u * ny) + 2u * ey + ((k >> 1u) & 1u)) * (2u * nx) + 2u * ex + (k & 1u);
    s += E[f] * M[k * 576u + r * 24u + c];
  }
  return s;
}` : `
@group(0) @binding(5) var<storage, read> KF: array<f32>;
fn kch(ef: u32, r: u32, c: u32) -> f32 { return KF[ef * 576u + r * 24u + c]; }`}
fn wt(ch: u32, a: u32, b: u32) -> f32 {
  var w = 1.0;
  for (var d = 0u; d < 3u; d++) {
    let X = (f32((ch >> d) & 1u) + f32((a >> d) & 1u)) * 0.5;
    w *= select(1.0 - X, X, ((b >> d) & 1u) == 1u);
  }
  return w;
}
${MAIN} {
  ${GID}
  let nec = P.nexc * P.neyc * P.nezc;
  if (gid >= nec * 24u) { return; }
  let ec = gid / 24u; let R = gid % 24u; let b = R / 3u; let d = R % 3u;
  let cx = ec % P.nexc; let cy = (ec / P.nexc) % P.neyc; let cz = ec / (P.nexc * P.neyc);
  var acc: array<f32, 24>;
  for (var t = 0u; t < 24u; t++) { acc[t] = 0.0; }
  for (var ch = 0u; ch < 8u; ch++) {
    let ef = ((2u * cz + (ch >> 2u)) * (2u * P.neyc) + 2u * cy + ((ch >> 1u) & 1u)) * (2u * P.nexc) + 2u * cx + (ch & 1u);
    var v: array<f32, 24>;
    for (var t = 0u; t < 24u; t++) { v[t] = 0.0; }
    for (var a = 0u; a < 8u; a++) {
      let w = wt(ch, a, b);
      if (w == 0.0) { continue; }
      for (var c = 0u; c < 24u; c++) { v[c] += w * kch(ef, 3u * a + d, c); }
    }
    for (var b2 = 0u; b2 < 8u; b2++) {
      for (var a2 = 0u; a2 < 8u; a2++) {
        let w = wt(ch, a2, b2);
        if (w == 0.0) { continue; }
        acc[3u * b2] += w * v[3u * a2]; acc[3u * b2 + 1u] += w * v[3u * a2 + 1u]; acc[3u * b2 + 2u] += w * v[3u * a2 + 2u];
      }
    }
  }
  for (var c = 0u; c < 24u; c++) { KC[ec * 576u + R * 24u + c] = acc[c]; }
}`;
}

// restriction (trilinear full weighting) with the coarse mask
export function restrictShader() {
  return `
struct Prm { nexc: u32, neyc: u32, nezc: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> RF: array<f32>;
@group(0) @binding(2) var<storage, read_write> BC: array<f32>;
@group(0) @binding(3) var<storage, read> FRC: array<f32>;
${MAIN} {
  ${GID}
  let nnx = P.nexc + 1u; let nny = P.neyc + 1u;
  if (gid >= nnx * nny * (P.nezc + 1u)) { return; }
  let I = i32(gid % nnx); let J = i32((gid / nnx) % nny); let K = i32(gid / (nnx * nny));
  let fx = 2 * i32(P.nexc) + 1; let fy = 2 * i32(P.neyc) + 1; let fz = 2 * i32(P.nezc) + 1;
  var acc = vec3f(0.0);
  for (var dk = -1; dk <= 1; dk++) { for (var dj = -1; dj <= 1; dj++) { for (var di = -1; di <= 1; di++) {
    let x = 2 * I + di; let y = 2 * J + dj; let z = 2 * K + dk;
    if (x < 0 || y < 0 || z < 0 || x >= fx || y >= fy || z >= fz) { continue; }
    let w = (1.0 - 0.5 * f32(abs(di))) * (1.0 - 0.5 * f32(abs(dj))) * (1.0 - 0.5 * f32(abs(dk)));
    let n = 3u * u32((z * fy + y) * fx + x);
    acc += w * vec3f(RF[n], RF[n + 1u], RF[n + 2u]);
  } } }
  let i = 3u * gid;
  BC[i] = acc.x * FRC[i]; BC[i + 1u] = acc.y * FRC[i + 1u]; BC[i + 2u] = acc.z * FRC[i + 2u];
}`;
}

// prolongation-add: XF += FRF * (trilinear interpolation of XC)
export function prolongShader() {
  return `
struct Prm { nexf: u32, neyf: u32, nezf: u32, p0: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> XC: array<f32>;
@group(0) @binding(2) var<storage, read_write> XF: array<f32>;
@group(0) @binding(3) var<storage, read> FRF: array<f32>;
${MAIN} {
  ${GID}
  let nnx = P.nexf + 1u; let nny = P.neyf + 1u;
  if (gid >= nnx * nny * (P.nezf + 1u)) { return; }
  let ix = gid % nnx; let iy = (gid / nnx) % nny; let iz = gid / (nnx * nny);
  let cx = P.nexf / 2u + 1u; let cy = P.neyf / 2u + 1u;
  var v = vec3f(0.0);
  for (var k = 0u; k < 8u; k++) {
    let I = ix / 2u + (k & 1u) * (ix & 1u); let J = iy / 2u + ((k >> 1u) & 1u) * (iy & 1u); let K = iz / 2u + (k >> 2u) * (iz & 1u);
    let n = 3u * ((K * cy + J) * cx + I);
    v += vec3f(XC[n], XC[n + 1u], XC[n + 2u]);
  }
  v *= 0.125;
  let i = 3u * gid;
  XF[i] += v.x * FRF[i]; XF[i + 1u] += v.y * FRF[i + 1u]; XF[i + 2u] += v.z * FRF[i + 2u];
}`;
}

// coarsest level: assemble the dense matrix from stored element matrices, mask, Cholesky (single workgroup)
export function coarseFactorShader() {
  return `
struct Prm { nex: u32, ney: u32, nez: u32, n: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(5) var<storage, read> KE: array<f32>;
@group(0) @binding(7) var<storage, read> FR: array<f32>;
var<workgroup> maxd: f32;
var<workgroup> od: array<f32, 1024>;
var<workgroup> sing: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = P.n;
  for (var t = lid; t < n * n; t += 256u) { A[t] = 0.0; }
  storageBarrier(); workgroupBarrier();
  let nex = i32(P.nex); let ney = i32(P.ney); let nez = i32(P.nez);
  let nnx = P.nex + 1u; let nny = P.ney + 1u;
  for (var i = lid; i < n; i += 256u) {
    let node = i / 3u; let d = i % 3u;
    let ix = i32(node % nnx); let iy = i32((node / nnx) % nny); let iz = i32(node / (nnx * nny));
    for (var a = 0u; a < 8u; a++) {
      let ex = ix - i32(a & 1u); let ey = iy - i32((a >> 1u) & 1u); let ez = iz - i32(a >> 2u);
      if (ex < 0 || ey < 0 || ez < 0 || ex >= nex || ey >= ney || ez >= nez) { continue; }
      let e = u32((ez * ney + ey) * nex + ex);
      let n0 = (u32(ez) * nny + u32(ey)) * nnx + u32(ex);
      let row = 3u * a + d;
      for (var c = 0u; c < 24u; c++) {
        let b = c / 3u;
        let col = 3u * (n0 + (b & 1u) + ((b >> 1u) & 1u) * nnx + (b >> 2u) * nnx * nny) + c % 3u;
        A[i * n + col] += KE[e * 576u + row * 24u + c];
      }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = lid; i < n; i += 256u) {
    if (FR[i] < 0.5) { for (var j = 0u; j < n; j++) { A[i * n + j] = 0.0; A[j * n + i] = 0.0; } }
  }
  storageBarrier(); workgroupBarrier();
  if (lid == 0u) {
    var m = 0.0;
    for (var i = 0u; i < n; i++) { m = max(m, A[i * n + i]); }
    maxd = m;
  }
  storageBarrier(); workgroupBarrier();
  let md = workgroupUniformLoad(&maxd);
  for (var i = lid; i < n; i += 256u) {
    if (A[i * n + i] < 1e-7 * md) { for (var j = 0u; j < n; j++) { A[i * n + j] = 0.0; A[j * n + i] = 0.0; } }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = lid; i < n; i += 256u) { if (A[i * n + i] == 0.0) { A[i * n + i] = 1.0; } }
  storageBarrier(); workgroupBarrier();
  for (var i = lid; i < n; i += 256u) { od[i] = A[i * n + i]; }
  workgroupBarrier();
  for (var k = 0u; k < n; k++) {
    if (lid == 0u) {
      let piv = A[k * n + k];
      if (piv > 1e-4 * od[k]) { A[k * n + k] = sqrt(piv); sing = 0u; } else { A[k * n + k] = sqrt(od[k]); sing = 1u; }
    }
    storageBarrier(); workgroupBarrier();
    let dkk = A[k * n + k];
    let dec = workgroupUniformLoad(&sing);
    for (var i = k + 1u + lid; i < n; i += 256u) { A[i * n + k] = select(A[i * n + k] / dkk, 0.0, dec == 1u); }
    storageBarrier(); workgroupBarrier();
    let m = n - k - 1u;
    for (var t = lid; t < m * m; t += 256u) {
      let i = k + 1u + t / m; let j = k + 1u + t % m;
      if (j <= i) { A[i * n + j] -= A[i * n + k] * A[j * n + k]; }
    }
    storageBarrier(); workgroupBarrier();
  }
}`;
}

// ---------------------------------------------------------------------------
// design kernels
// ---------------------------------------------------------------------------
export const designStruct = `
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           pen: f32, emin: f32, e0: f32, nun: f32,
           gamn: f32, eps: f32, invcref: f32, mv: f32,
           sbase: u32, s0: f32, s1: f32, s2: f32,
           s3: f32, gslot: u32, gmax: f32, ffslot: u32,
           smax: f32, p0: u32, p1: u32, p2: u32 };`;
export const MV_WORD = 11;

export function lapCode(arr) {
  return `
  let sxy = P.nex * P.ney;
  let ex = i % P.nex; let ey = (i / P.nex) % P.ney; let ez = i / sxy;
  let ce = ${arr}[i];
  var lap = 0.0; var nb = 0.0;
  if (ex > 0u) { lap += ce - ${arr}[i - 1u]; nb += 1.0; }
  if (ex + 1u < P.nex) { lap += ce - ${arr}[i + 1u]; nb += 1.0; }
  if (ey > 0u) { lap += ce - ${arr}[i - P.nex]; nb += 1.0; }
  if (ey + 1u < P.ney) { lap += ce - ${arr}[i + P.nex]; nb += 1.0; }
  if (ez > 0u) { lap += ce - ${arr}[i - sxy]; nb += 1.0; }
  if (ez + 1u < P.nez) { lap += ce - ${arr}[i + sxy]; nb += 1.0; }`;
}
// squared differences to the +x, +y, +z neighbors (each edge counted once)
function edgeCode(v, arr, out) {
  return `
  if (ex + 1u < P.nex) { let d = ${v} - ${arr}[i + 1u]; ${out} += d * d; }
  if (ey + 1u < P.ney) { let d = ${v} - ${arr}[i + P.nex]; ${out} += d * d; }
  if (ez + 1u < P.nez) { let d = ${v} - ${arr}[i + sxy]; ${out} += d * d; }`;
}

export function elemKernel(helpers, decls, body) {
  return `
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
${decls}
${helpers}
${MAIN} {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.n) { return; }
  ${body}
}`;
}

// element strain energy u_e^T K0 u_e (masked, relative to node 0)
export function elemEnergyShader(helpers) {
  return elemKernel(helpers, `
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> SE: array<f32>;
@group(0) @binding(3) var<storage, read> K0: array<f32>;
@group(0) @binding(4) var<storage, read> FR: array<f32>;
fn xv(n: u32) -> vec3f { let k = 3u * n; return vec3f(X[k] * FR[k], X[k + 1u] * FR[k + 1u], X[k + 2u] * FR[k + 2u]); }`, `
  let ex = i % P.nex; let ey = (i / P.nex) % P.ney; let ez = i / (P.nex * P.ney);
  let nnx = P.nex + 1u; let nny = P.ney + 1u;
  let n0 = (ez * nny + ey) * nnx + ex;
  let t0 = xv(n0);
  var xe: array<f32, 24>;
  for (var b = 0u; b < 8u; b++) {
    let v = xv(n0 + (b & 1u) + ((b >> 1u) & 1u) * nnx + (b >> 2u) * nnx * nny) - t0;
    xe[3u * b] = v.x; xe[3u * b + 1u] = v.y; xe[3u * b + 2u] = v.z;
  }
  var s = 0.0;
  for (var r = 0u; r < 24u; r++) {
    var t = 0.0;
    for (var c = 0u; c < 24u; c++) { t += K0[r * 24u + c] * xe[c]; }
    s += xe[r] * t;
  }
  SE[i] = s;`);
}

export function sdsGradShader(helpers) {
  return elemKernel(helpers, `
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<f32>;
@group(0) @binding(4) var<storage, read_write> G: array<f32>;`, `
  ${lapCode('PHI')}
  let a = AE[i];
  let e = Ei(ce); let de = dEi(ce);
  G[i] = -a * de / (e * e) + P.nun + P.gamn * (P.eps * lap + dpsi(ce) / P.eps);`);
}

export function diff1dShader(axis) {
  const off = ['1u', 'P.nex', 'P.nex * P.ney'][axis];
  const coord = ['i % P.nex', '(i / P.nex) % P.ney', 'i / (P.nex * P.ney)'][axis];
  const lim = ['P.nex', 'P.ney', 'P.nez'][axis];
  return `
struct U { nex: u32, ney: u32, nez: u32, w: f32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${MAIN} {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.nex * P.ney * P.nez) { return; }
  let q = ${coord};
  let c = X[i];
  var acc = 0.0;
  if (q > 0u) { acc += X[i - ${off}] - c; }
  if (q + 1u < ${lim}) { acc += X[i + ${off}] - c; }
  Y[i] = c + P.w * acc;
}`;
}

export const designReduce = {
  objective: {
    bindings: [{ name: 'PHI' }],
    expr: `
  ${lapCode('PHI')}
  var edge = 0.0;
  ${edgeCode('ce', 'PHI', 'edge')}
  c0 = vec4f(P.nun * ce, P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps), ce, 0.0);`,
  },
  mmEval: {
    bindings: [{ name: 'PHI' }, { name: 'AE' }, { name: 'CAND', type: 'vec4f' }, { name: 'LIN' }],
    expr: `
  let sxy = P.nex * P.ney;
  let ex = i % P.nex; let ey = (i / P.nex) % P.ney; let ez = i / sxy;
  let a = AE[i];
  let cv = CAND[i];
  var ec = vec4f(Ei(cv.x), Ei(cv.y), Ei(cv.z), Ei(cv.w));
  var edge = vec4f(0.0);
  ${edgeCode('cv', 'CAND', 'edge')}
  let ps = vec4f(psi(cv.x), psi(cv.y), psi(cv.z), psi(cv.w));
  c0 = a / ec + P.nun * cv + P.gamn * (0.5 * P.eps * edge + ps / P.eps) + LIN[i] * cv;
  let p = PHI[i];
  var e1 = 0.0;
  ${edgeCode('p', 'PHI', 'e1')}
  c1 = vec4f(a / Ei(p) + P.nun * p + P.gamn * (0.5 * P.eps * e1 + psi(p) / P.eps) + LIN[i] * p, 0.0, 0.0, 0.0);`,
  },
};

// uniform vertical load -fy on the nodes of a horizontal rectangle [ix0,ix1] x {iy} x [iz0,iz1]
export function loadShader() {
  return `
struct U { nnx: u32, nny: u32, nnz: u32, iy: u32, ix0: u32, ix1: u32, iz0: u32, iz1: u32, fy: f32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> F: array<f32>;
@group(0) @binding(2) var<storage, read> FR: array<f32>;
${MAIN} {
  ${GID}
  if (gid >= P.nnx * P.nny * P.nnz) { return; }
  let ix = gid % P.nnx; let iy = (gid / P.nnx) % P.nny; let iz = gid / (P.nnx * P.nny);
  let on = iy == P.iy && ix >= P.ix0 && ix <= P.ix1 && iz >= P.iz0 && iz <= P.iz1;
  F[3u * gid] = 0.0;
  F[3u * gid + 1u] = select(0.0, P.fy, on) * FR[3u * gid + 1u];
  F[3u * gid + 2u] = 0.0;
}`;
}

// Local relaxation step ("smoother" of the design update): every cell minimizes its own term of a separable
// majorizer of the MM surrogate. The surrogate's only coupling is the gradient energy
// Q = gamn*eps/2 * sum_edges (phi_i - phi_j)^2, bounded by Q(phi + d) <= Q + sum_i gq*lap_i*d_i + gq*nb_i*d_i^2
// (Gershgorin: d^T L d <= 2 sum_i nb_i d_i^2). All other terms (compliance bound a/E, volume, double well) are
// per cell and evaluated exactly, so any per-cell decrease decreases the surrogate, hence J (monotone MM step).
// Candidates: a Newton step of the cell's term and its halvings; the best one that decreases the term wins.
export function relaxShader(helpers) {
  return elemKernel(helpers, `
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<f32>;
@group(0) @binding(3) var<storage, read> LIN: array<f32>;
@group(0) @binding(4) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;`, `
  ${lapCode('PHI')}
  let ok = S[P.gslot] <= P.gmax * S[P.ffslot]; // same state-accuracy gate as the SDS step
  if (!ok) { OUT[i] = ce; return; }
  let a = AE[i]; let lin = LIN[i];
  let gq = P.gamn * P.eps;
  let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
  let gr = -a * de / (e * e) + P.nun + lin + P.gamn * dpsi(ce) / P.eps + gq * lap;
  let fc = a * (2.0 * de * de / (e * e * e) - d2e / (e * e));
  let h = max(fc, 0.0) + 2.0 * P.gamn / P.eps + 2.0 * gq * nb + 1e-30;
  let st = clamp(-gr / h, -P.mv, P.mv);
  let f0 = a / e + P.gamn * psi(ce) / P.eps;
  var best = 0.0; var bv = 0.0;
  var s = st;
  for (var k = 0; k < 4; k++) {
    let x = clamp(ce + s, 0.0, 1.0); let d = x - ce;
    let v = a / Ei(x) + P.gamn * psi(x) / P.eps - f0 + (P.nun + lin + gq * lap) * d + gq * nb * d * d;
    if (v < bv) { bv = v; best = d; }
    s *= 0.5;
  }
  OUT[i] = ce + best;`);
}
