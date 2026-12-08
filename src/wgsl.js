// WGSL generators for the 2D phase-field topology optimization prototype.
// Conventions
//   elements: e = ey*nex + ex, nodes: n = iy*(nex+1) + ix, dofs interleaved (2n, 2n+1)
//   element local nodes (CCW): 0:(ex,ey) 1:(ex+1,ey) 2:(ex+1,ey+1) 3:(ex,ey+1)
//   binding 0 is always a uniform struct.

export const WG = 256;

// ---------------------------------------------------------------------------
// Operator kernels: matvec / residual / damped Jacobi sweep / diagonal
// level0: K_e = E[e] * K0 with Dirichlet mask FR (1 = free); levelk: explicit K_e (64 floats)
// ---------------------------------------------------------------------------
function opCommon(level0) {
  return `
struct Prm { nex: u32, ney: u32, omega: f32, pad: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
${level0 ? `
@group(0) @binding(5) var<storage, read> E: array<f32>;
@group(0) @binding(6) var<storage, read> K0: array<f32>;
@group(0) @binding(7) var<storage, read> FR: array<f32>;
fn km(e: u32, r: u32, c: u32) -> f32 { return E[e] * K0[r * 8u + c]; }
fn xv(n: u32) -> vec2f { let i = 2u * n; return vec2f(X[i] * FR[i], X[i + 1u] * FR[i + 1u]); }
fn fr(i: u32) -> f32 { return FR[i]; }
` : `
@group(0) @binding(5) var<storage, read> KE: array<f32>;
fn km(e: u32, r: u32, c: u32) -> f32 { return KE[e * 64u + r * 8u + c]; }
fn xv(n: u32) -> vec2f { let i = 2u * n; return vec2f(X[i], X[i + 1u]); }
fn fr(i: u32) -> f32 { return 1.0; }
`}
// relative-displacement trick only where element matrices annihilate translations (level 0, unmasked K0)
const REL: bool = ${level0 ? 'true' : 'false'};
fn applyNode(ix: i32, iy: i32) -> vec2f {
  let nex = i32(P.nex); let ney = i32(P.ney); let nnx = nex + 1;
  var acc = vec2f(0.0);
  for (var k = 0; k < 4; k++) {
    var ex = ix; var ey = iy;
    if (k == 1 || k == 2) { ex = ix - 1; }
    if (k == 2 || k == 3) { ey = iy - 1; }
    if (ex < 0 || ey < 0 || ex >= nex || ey >= ney) { continue; }
    let e = u32(ey * nex + ex);
    let n0 = u32(ey * nnx + ex);
    // element products from displacements relative to node 0: K_e annihilates rigid translations, and this
    // avoids catastrophic fp32 cancellation for floating (soft-supported) islands with huge displacements
    let t0 = select(vec2f(0.0), xv(n0), REL);
    let x1 = xv(n0 + 1u) - t0; let x2 = xv(n0 + u32(nnx) + 1u) - t0; let x3 = xv(n0 + u32(nnx)) - t0;
    let x0 = xv(n0) - t0;
    var xe = array<f32, 8>(x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y);
    let r0 = u32(2 * k);
    var s0 = 0.0; var s1 = 0.0;
    for (var c = 0u; c < 8u; c++) { s0 += km(e, r0, c) * xe[c]; s1 += km(e, r0 + 1u, c) * xe[c]; }
    acc += vec2f(s0, s1);
  }
  return acc;
}
`;
}

// mode: 'matvec' Y = A X ; 'resid' Y = B - A X ; 'jacobi' Y = X + w D^-1 (B - A X)
export function opShader(level0, mode) {
  const decl = `
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${mode !== 'matvec' ? '@group(0) @binding(3) var<storage, read> B: array<f32>;' : ''}
${mode === 'jacobi' ? '@group(0) @binding(4) var<storage, read> ID: array<f32>;' : ''}
`;
  let body;
  if (mode === 'matvec') body = `Y[i] = a.x * fr(i); Y[i + 1u] = a.y * fr(i + 1u);`;
  else if (mode === 'resid') body = `Y[i] = (B[i] - a.x) * fr(i); Y[i + 1u] = (B[i + 1u] - a.y) * fr(i + 1u);`;
  else body = `Y[i] = X[i] + P.omega * ID[i] * (B[i] - a.x); Y[i + 1u] = X[i + 1u] + P.omega * ID[i + 1u] * (B[i + 1u] - a.y);`;
  return decl + opCommon(level0) + `
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let node = g.x + g.y * nw.x * ${WG}u;
  let nnx = P.nex + 1u;
  if (node >= nnx * (P.ney + 1u)) { return; }
  let a = applyNode(i32(node % nnx), i32(node / nnx));
  let i = 2u * node;
  ${body}
}`;
}

// Jacobi sweep from zero initial guess: Y = w D^-1 B
export function jacobi0Shader() {
  return `
struct Prm { n: u32, omega: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> ID: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.n) { return; }
  Y[i] = P.omega * ID[i] * B[i];
}`;
}

export function diagShader(level0) {
  return `
struct Prm { nex: u32, ney: u32, omega: f32, pad: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> ID: array<f32>;
${level0 ? `
@group(0) @binding(5) var<storage, read> E: array<f32>;
@group(0) @binding(6) var<storage, read> K0: array<f32>;
@group(0) @binding(7) var<storage, read> FR: array<f32>;
fn km(e: u32, r: u32) -> f32 { return E[e] * K0[r * 9u]; }
fn fr(i: u32) -> f32 { return FR[i]; }
` : `
@group(0) @binding(5) var<storage, read> KE: array<f32>;
fn km(e: u32, r: u32) -> f32 { return KE[e * 64u + r * 9u]; }
fn fr(i: u32) -> f32 { return 1.0; }
`}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let node = g.x + g.y * nw.x * ${WG}u;
  let nnx = P.nex + 1u;
  if (node >= nnx * (P.ney + 1u)) { return; }
  let ix = i32(node % nnx); let iy = i32(node / nnx);
  let nex = i32(P.nex); let ney = i32(P.ney);
  var d = vec2f(0.0);
  for (var k = 0; k < 4; k++) {
    var ex = ix; var ey = iy;
    if (k == 1 || k == 2) { ex = ix - 1; }
    if (k == 2 || k == 3) { ey = iy - 1; }
    if (ex < 0 || ey < 0 || ex >= nex || ey >= ney) { continue; }
    let e = u32(ey * nex + ex);
    d += vec2f(km(e, u32(2 * k)), km(e, u32(2 * k + 1)));
  }
  let i = 2u * node;
  let tiny = 1e-30;
  ID[i] = select(0.0, fr(i) / d.x, d.x > tiny);
  ID[i + 1u] = select(0.0, fr(i + 1u) / d.y, d.y > tiny);
}`;
}

// Galerkin coarsening of element matrices: K_C = sum_children P_c^T K_c P_c (exact for nested Q1 + bilinear P)
export function coarsenShader(level0) {
  return `
struct Prm { nexc: u32, neyc: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> KC: array<f32>;
${level0 ? `
@group(0) @binding(5) var<storage, read> E: array<f32>;
@group(0) @binding(6) var<storage, read> K0: array<f32>;
@group(0) @binding(7) var<storage, read> FR: array<f32>;
` : `
@group(0) @binding(5) var<storage, read> KF: array<f32>;
`}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let ec = g.x + g.y * nw.x * ${WG}u;
  if (ec >= P.nexc * P.neyc) { return; }
  let cx = ec % P.nexc; let cy = ec / P.nexc;
  let nexf = 2u * P.nexc; let nnxf = nexf + 1u;
  var acc: array<f32, 64>;
  for (var t = 0u; t < 64u; t++) { acc[t] = 0.0; }
  var lx = array<f32, 4>(0.0, 1.0, 1.0, 0.0);
  var ly = array<f32, 4>(0.0, 0.0, 1.0, 1.0);
  for (var ch = 0u; ch < 4u; ch++) {
    let ci = ch % 2u; let cj = ch / 2u;
    let fx = 2u * cx + ci; let fy = 2u * cy + cj;
    let ef = fy * nexf + fx;
    // child element matrix
    var kc: array<f32, 64>;
    ${level0 ? `
    let n0 = fy * nnxf + fx;
    var nd = array<u32, 4>(n0, n0 + 1u, n0 + nnxf + 1u, n0 + nnxf);
    var m: array<f32, 8>;
    for (var a = 0u; a < 4u; a++) { m[2u * a] = FR[2u * nd[a]]; m[2u * a + 1u] = FR[2u * nd[a] + 1u]; }
    let ee = E[ef];
    for (var r = 0u; r < 8u; r++) { for (var c = 0u; c < 8u; c++) { kc[r * 8u + c] = ee * K0[r * 8u + c] * m[r] * m[c]; } }
    ` : `
    for (var t = 0u; t < 64u; t++) { kc[t] = KF[ef * 64u + t]; }
    `}
    // weights W[a][b]: fine local node a -> coarse local node b
    var w: array<f32, 16>;
    for (var a = 0u; a < 4u; a++) {
      let X = (f32(ci) + lx[a]) * 0.5; let Y = (f32(cj) + ly[a]) * 0.5;
      for (var b = 0u; b < 4u; b++) {
        let wx = select(1.0 - X, X, lx[b] > 0.5);
        let wy = select(1.0 - Y, Y, ly[b] > 0.5);
        w[a * 4u + b] = wx * wy;
      }
    }
    // T = Kc * P  (8x8), P[2a+d][2b+d] = w[a][b]
    var tm: array<f32, 64>;
    for (var r = 0u; r < 8u; r++) {
      for (var b = 0u; b < 4u; b++) {
        var s0 = 0.0; var s1 = 0.0;
        for (var a = 0u; a < 4u; a++) {
          let wab = w[a * 4u + b];
          s0 += kc[r * 8u + 2u * a] * wab;
          s1 += kc[r * 8u + 2u * a + 1u] * wab;
        }
        tm[r * 8u + 2u * b] = s0; tm[r * 8u + 2u * b + 1u] = s1;
      }
    }
    // acc += P^T T
    for (var b = 0u; b < 4u; b++) {
      for (var c = 0u; c < 8u; c++) {
        var s0 = 0.0; var s1 = 0.0;
        for (var a = 0u; a < 4u; a++) {
          let wab = w[a * 4u + b];
          s0 += wab * tm[(2u * a) * 8u + c];
          s1 += wab * tm[(2u * a + 1u) * 8u + c];
        }
        acc[(2u * b) * 8u + c] += s0; acc[(2u * b + 1u) * 8u + c] += s1;
      }
    }
  }
  for (var t = 0u; t < 64u; t++) { KC[ec * 64u + t] = acc[t]; }
}`;
}

// restriction: Bc = P^T Rf (bilinear full weighting)
export function restrictShader() {
  return `
struct Prm { nexc: u32, neyc: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> RF: array<f32>;
@group(0) @binding(2) var<storage, read_write> BC: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nc = g.x + g.y * nw.x * ${WG}u;
  let nnxc = P.nexc + 1u;
  if (nc >= nnxc * (P.neyc + 1u)) { return; }
  let I = i32(nc % nnxc); let J = i32(nc / nnxc);
  let nnxf = 2 * i32(P.nexc) + 1; let nnyf = 2 * i32(P.neyc) + 1;
  var acc = vec2f(0.0);
  for (var dj = -1; dj <= 1; dj++) {
    for (var di = -1; di <= 1; di++) {
      let fx = 2 * I + di; let fy = 2 * J + dj;
      if (fx < 0 || fy < 0 || fx >= nnxf || fy >= nnyf) { continue; }
      let w = (1.0 - 0.5 * f32(abs(di))) * (1.0 - 0.5 * f32(abs(dj)));
      let fn_ = u32(fy * nnxf + fx);
      acc += w * vec2f(RF[2u * fn_], RF[2u * fn_ + 1u]);
    }
  }
  BC[2u * nc] = acc.x; BC[2u * nc + 1u] = acc.y;
}`;
}

// prolongation-add: Xf += mask * P Xc
export function prolongShader(level0) {
  return `
struct Prm { nexf: u32, neyf: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> XC: array<f32>;
@group(0) @binding(2) var<storage, read_write> XF: array<f32>;
${level0 ? '@group(0) @binding(3) var<storage, read> FR: array<f32>;' : ''}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nf = g.x + g.y * nw.x * ${WG}u;
  let nnxf = P.nexf + 1u;
  if (nf >= nnxf * (P.neyf + 1u)) { return; }
  let ix = nf % nnxf; let iy = nf / nnxf;
  let nnxc = P.nexf / 2u + 1u;
  let I0 = ix / 2u; let J0 = iy / 2u;
  let I1 = I0 + (ix & 1u); let J1 = J0 + (iy & 1u);
  let a = 2u * (J0 * nnxc + I0); let b = 2u * (J0 * nnxc + I1);
  let c = 2u * (J1 * nnxc + I0); let d = 2u * (J1 * nnxc + I1);
  let v = 0.25 * (vec2f(XC[a], XC[a + 1u]) + vec2f(XC[b], XC[b + 1u]) + vec2f(XC[c], XC[c + 1u]) + vec2f(XC[d], XC[d + 1u]));
  let i = 2u * nf;
  ${level0 ? 'XF[i] += v.x * FR[i]; XF[i + 1u] += v.y * FR[i + 1u];' : 'XF[i] += v.x; XF[i + 1u] += v.y;'}
}`;
}

// coarsest level: assemble dense matrix from element matrices and Cholesky-factor it (single workgroup)
export function coarseFactorShader() {
  return `
struct Prm { nex: u32, ney: u32, n: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(5) var<storage, read> KE: array<f32>;
var<workgroup> maxd: f32;
var<workgroup> od: array<f32, 1024>;
var<workgroup> sing: u32;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = P.n;
  for (var t = lid; t < n * n; t += 256u) { A[t] = 0.0; }
  storageBarrier(); workgroupBarrier();
  let nex = i32(P.nex); let ney = i32(P.ney); let nnx = nex + 1;
  for (var i = lid; i < n; i += 256u) {
    let node = i / 2u; let d = i % 2u;
    let ix = i32(node % u32(nnx)); let iy = i32(node / u32(nnx));
    for (var k = 0; k < 4; k++) {
      var ex = ix; var ey = iy;
      if (k == 1 || k == 2) { ex = ix - 1; }
      if (k == 2 || k == 3) { ey = iy - 1; }
      if (ex < 0 || ey < 0 || ex >= nex || ey >= ney) { continue; }
      let e = u32(ey * nex + ex);
      let n0 = u32(ey * nnx + ex);
      var nd = array<u32, 4>(n0, n0 + 1u, n0 + u32(nnx) + 1u, n0 + u32(nnx));
      let row = u32(2 * k) + d;
      for (var c = 0u; c < 8u; c++) {
        let col = 2u * nd[c / 2u] + (c % 2u);
        A[i * n + col] += KE[e * 64u + row * 8u + c];
      }
    }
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
    if (A[i * n + i] < 1e-7 * md) {
      for (var j = 0u; j < n; j++) { A[i * n + j] = 0.0; A[j * n + i] = 0.0; }
    }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = lid; i < n; i += 256u) {
    if (A[i * n + i] == 0.0) { A[i * n + i] = 1.0; }
  }
  storageBarrier(); workgroupBarrier();
  for (var i = lid; i < n; i += 256u) { od[i] = A[i * n + i]; }
  workgroupBarrier();
  for (var k = 0u; k < n; k++) {
    // modified Cholesky: pivots that fp32 cancellation drives below 1e-5 of the original diagonal are floored
    // (near-singular coarse problems right after an edit); the result is still an SPD preconditioner
    // a pivot that rounding drove below 1e-4 of its original diagonal (or negative) marks a numerically
    // singular coarse dof: decouple it (own diagonal, no column couplings) so the factor stays bounded and SPD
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

export function coarseSolveShader() {
  return `
struct Prm { nex: u32, ney: u32, n: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> X: array<f32>;
var<workgroup> y: array<f32, 1024>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  let n = P.n;
  for (var i = lid; i < n; i += 256u) { y[i] = B[i]; }
  workgroupBarrier();
  for (var k = 0u; k < n; k++) {
    if (lid == 0u) { y[k] = y[k] / A[k * n + k]; }
    workgroupBarrier();
    let yk = y[k];
    for (var i = k + 1u + lid; i < n; i += 256u) { y[i] -= A[i * n + k] * yk; }
    workgroupBarrier();
  }
  for (var kk = 0u; kk < n; kk++) {
    let k = n - 1u - kk;
    if (lid == 0u) { y[k] = y[k] / A[k * n + k]; }
    workgroupBarrier();
    let yk = y[k];
    for (var i = lid; i < k; i += 256u) { y[i] -= A[k * n + i] * yk; }
    workgroupBarrier();
  }
  for (var i = lid; i < n; i += 256u) { X[i] = y[i]; }
}`;
}

// ---------------------------------------------------------------------------
// Reductions: 8 channels (two vec4) per element, two passes
// ---------------------------------------------------------------------------
// spec: { uniformStruct: 'struct U {...}', bindings: [{name, type}], expr: WGSL statements using index i, setting c0,c1 }
export function reduceShader(spec) {
  const binds = spec.bindings.map((b, k) => `@group(0) @binding(${k + 2}) var<storage, read> ${b.name}: array<${b.type || 'f32'}>;`).join('\n');
  return `
${spec.uniformStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> PART: array<vec4f>;
${binds}
${spec.helpers || ''}
var<workgroup> sh0: array<vec4f, 256>;
var<workgroup> sh1: array<vec4f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  var a0 = vec4f(0.0); var a1 = vec4f(0.0);
  let stride = nw.x * 256u;
  for (var i = wid.x * 256u + lid; i < P.n; i += stride) {
    var c0 = vec4f(0.0); var c1 = vec4f(0.0);
    ${spec.expr}
    a0 += c0; a1 += c1;
  }
  sh0[lid] = a0; sh1[lid] = a1;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh0[lid] += sh0[lid + s]; sh1[lid] += sh1[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[2u * wid.x] = sh0[0]; PART[2u * wid.x + 1u] = sh1[0]; }
}`;
}

export function reduceFinalShader() {
  return `
struct U { nparts: u32, s0: i32, s1: i32, s2: i32, s3: i32, s4: i32, s5: i32, s6: i32, s7: i32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> S: array<f32>;
var<workgroup> sh0: array<vec4f, 256>;
var<workgroup> sh1: array<vec4f, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32) {
  var a0 = vec4f(0.0); var a1 = vec4f(0.0);
  for (var i = lid; i < P.nparts; i += 256u) { a0 += PART[2u * i]; a1 += PART[2u * i + 1u]; }
  sh0[lid] = a0; sh1[lid] = a1;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh0[lid] += sh0[lid + s]; sh1[lid] += sh1[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let r0 = sh0[0]; let r1 = sh1[0];
    if (P.s0 >= 0) { S[P.s0] = r0.x; }
    if (P.s1 >= 0) { S[P.s1] = r0.y; }
    if (P.s2 >= 0) { S[P.s2] = r0.z; }
    if (P.s3 >= 0) { S[P.s3] = r0.w; }
    if (P.s4 >= 0) { S[P.s4] = r1.x; }
    if (P.s5 >= 0) { S[P.s5] = r1.y; }
    if (P.s6 >= 0) { S[P.s6] = r1.z; }
    if (P.s7 >= 0) { S[P.s7] = r1.w; }
  }
}`;
}

// ---------------------------------------------------------------------------
// Vector ops with coefficients read from the scalar slot buffer S
// coef = c * ((ia>=0 ? S[ia] : 1) - (ib>=0 ? S[ib] : 0)) / (id>=0 ? S[id] : 1)
// ---------------------------------------------------------------------------
const coefStruct = `struct U { n: u32, c: f32, ia: i32, ib: i32, id: i32, p0: u32, p1: u32, p2: u32 };`;
const coefFn = `
fn coef() -> f32 {
  var num = 1.0; if (P.ia >= 0) { num = S[P.ia]; }
  if (P.ib >= 0) { num -= S[P.ib]; }
  var den = 1.0; if (P.id >= 0) { den = S[P.id]; }
  if (!(den > 0.0) && P.id >= 0) { return 0.0; } // guard: CG curvature / quasi-Newton denominators must be positive
  let k = P.c * num / den;
  if (!(abs(k) < 3.0e38)) { return 0.0; }
  return k;
}`;

// kind: 'axpy' Y += coef X ; 'xpby' Y = X + coef Y ; 'scale' Y *= coef ; 'copy' Y = X
export function vecShader(kind) {
  const usesX = kind !== 'scale';
  const body = {
    axpy: 'if (k != 0.0) { Y[i] += k * X[i]; }',
    xpby: 'Y[i] = X[i] + k * Y[i];',
    scale: 'Y[i] = k * Y[i];',
    copy: 'Y[i] = X[i];',
  }[kind];
  return `
${coefStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
${usesX ? '@group(0) @binding(3) var<storage, read> X: array<f32>;' : ''}
${coefFn}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.n) { return; }
  let k = coef();
  ${kind === 'copy' ? '_ = k;' : ''}
  ${body}
}`;
}

// ---------------------------------------------------------------------------
// Design (phase field) kernels
// ---------------------------------------------------------------------------
export const designStruct = `
struct U { nex: u32, ney: u32, n: u32, pen: f32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, invcref: f32, mv: f32, sbase: u32,
           s0: f32, s1: f32, s2: f32, s3: f32,
           gslot: u32, gmax: f32, ffslot: u32, smax: f32 };`;

export const designHelpers = `
fn Ei(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return P.emin + pow(max(t, 1e-12), P.pen) * (P.e0 - P.emin); }
fn dEi(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return P.pen * pow(max(t, 1e-12), P.pen - 1.0) * (P.e0 - P.emin); }
fn d2Ei(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return P.pen * (P.pen - 1.0) * pow(max(t, 1e-12), P.pen - 2.0) * (P.e0 - P.emin); }
fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }
fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }
`;

// neighbor helpers over a per-element array named ARR
function lapCode(arr, comp = '') {
  return `
  let ex = i % P.nex; let ey = i / P.nex;
  let ce = ${arr}[i]${comp};
  var lap = 0.0; var nb = 0.0;
  if (ex > 0u) { lap += ce - ${arr}[i - 1u]${comp}; nb += 1.0; }
  if (ex + 1u < P.nex) { lap += ce - ${arr}[i + 1u]${comp}; nb += 1.0; }
  if (ey > 0u) { lap += ce - ${arr}[i - P.nex]${comp}; nb += 1.0; }
  if (ey + 1u < P.ney) { lap += ce - ${arr}[i + P.nex]${comp}; nb += 1.0; }`;
}

function elemKernel(decls, body) {
  return `
${designStruct}
@group(0) @binding(0) var<uniform> P: U;
${decls}
${designHelpers}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.n) { return; }
  ${body}
}`;
}

// E = interpolation(phi)
export function interpShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> E: array<f32>;`, `E[i] = Ei(PHI[i]);`);
}

// element strain energy density s_e = u_e^T K0 u_e (masked u)
export function elemEnergyShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> SE: array<f32>;
@group(0) @binding(3) var<storage, read> K0: array<f32>;
@group(0) @binding(4) var<storage, read> FR: array<f32>;`, `
  let ex = i % P.nex; let ey = i / P.nex;
  let nnx = P.nex + 1u;
  let n0 = ey * nnx + ex;
  var nd = array<u32, 4>(n0, n0 + 1u, n0 + nnx + 1u, n0 + nnx);
  var xe: array<f32, 8>;
  for (var a = 0u; a < 4u; a++) {
    xe[2u * a] = X[2u * nd[a]] * FR[2u * nd[a]];
    xe[2u * a + 1u] = X[2u * nd[a] + 1u] * FR[2u * nd[a] + 1u];
  }
  let tx = xe[0]; let ty = xe[1];
  for (var a = 0u; a < 4u; a++) { xe[2u * a] -= tx; xe[2u * a + 1u] -= ty; }
  var s = 0.0;
  for (var r = 0u; r < 8u; r++) {
    var t = 0.0;
    for (var c = 0u; c < 8u; c++) { t += K0[r * 8u + c] * xe[c]; }
    s += xe[r] * t;
  }
  SE[i] = s;`);
}

// gradient of J = C/Cref + nu*vol + gamma*per  (C from exact-ish state energies SE)
export function gradShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> SE: array<f32>;
@group(0) @binding(3) var<storage, read_write> G: array<f32>;`, `
  ${lapCode('PHI')}
  G[i] = -dEi(ce) * SE[i] * P.invcref + P.nun + P.gamn * (P.eps * lap + dpsi(ce) / P.eps);`);
}

// MM prep: a_e = E_e^2 s_e / Cref
export function mmPrepShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> SE: array<f32>;
@group(0) @binding(3) var<storage, read_write> AE: array<f32>;`, `
  let e = Ei(PHI[i]);
  AE[i] = e * e * SE[i] * P.invcref;`);
}

// MM candidates: diagonal-Newton projected steps of the majorizer at 4 step multipliers
export function mmCandShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<f32>;
@group(0) @binding(3) var<storage, read_write> CAND: array<vec4f>;
@group(0) @binding(4) var<storage, read> LIN: array<f32>;`, `
  ${lapCode('PHI')}
  let a = AE[i];
  let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
  let gm = -a * de / (e * e) + P.nun + P.gamn * (P.eps * lap + dpsi(ce) / P.eps) + LIN[i];
  let hc = a * (2.0 * de * de / (e * e * e) + abs(d2e) / (e * e));
  let h = hc + P.gamn * (P.eps * nb + 2.0 / P.eps) + 1e-30;
  let st = -gm / h;
  let s = vec4f(P.s0, P.s1, P.s2, P.s3);
  CAND[i] = clamp(vec4f(ce) + clamp(s * st, vec4f(-P.mv), vec4f(P.mv)), vec4f(0.0), vec4f(1.0));`);
}

// MM select: pick the best candidate if it decreases the majorizer
export function mmSelectShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> CAND: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;`, `
  let b = P.sbase;
  let m = vec4f(S[b], S[b + 1u], S[b + 2u], S[b + 3u]);
  let mc = S[b + 4u];
  var best = mc; var k = -1;
  // gate: no design move while the tracked state is inaccurate (S[gslot] = r.r of the state residual)
  let ok = S[P.gslot] <= P.gmax * S[P.ffslot]; // gmax = gate^2, S[ffslot] = |f|^2
  if (ok) { for (var j = 0; j < 4; j++) { if (m[j] < best) { best = m[j]; k = j; } } }
  if (k >= 0) { PHI[i] = CAND[i][k]; }
  if (i == 0u) {
    S[b + 5u] = f32(k);
    // adapt the step scale used by dirLadder: grow when the longest step wins, shrink when only the shortest (or none) does
    let sc = S[126u];
    if (ok && k == 0) { S[126u] = min(sc * 2.0, P.smax); }
    if (ok && (k == 3 || k < 0)) { S[126u] = max(sc * 0.5, 1e-3); }
  }`);
}

// L-BFGS helpers
// projected trial: PHIT = clamp(PHI + clamp(coef*D, -mv, mv), 0, 1)
export function stepShader() {
  return `
struct U { n: u32, c: f32, ia: i32, ib: i32, id: i32, mv: f32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> PHIT: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<f32>;
@group(0) @binding(4) var<storage, read> D: array<f32>;
${coefFn}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.n) { return; }
  let k = coef();
  PHIT[i] = clamp(PHI[i] + clamp(k * D[i], -P.mv, P.mv), 0.0, 1.0);
}`;
}

// active-set mask: Q = G where free, 0 where at bound and pushing out
export function maskGradShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> Q: array<f32>;`, `
  let p = PHI[i]; let gg = G[i];
  let fixed = (p <= 0.0 && gg > 0.0) || (p >= 1.0 && gg < 0.0);
  Q[i] = select(gg, 0.0, fixed);`);
}

// negate + mask direction in place: D = -D * free
export function negMaskShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> G: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;`, `
  let p = PHI[i]; let gg = G[i];
  let fixed = (p <= 0.0 && gg > 0.0) || (p >= 1.0 && gg < 0.0);
  D[i] = select(-D[i], 0.0, fixed);`);
}

// L-BFGS pair: SV = A - B ; YV = C - Dv
export function pairShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PN: array<f32>;
@group(0) @binding(2) var<storage, read> PO: array<f32>;
@group(0) @binding(3) var<storage, read> GN: array<f32>;
@group(0) @binding(4) var<storage, read> GO: array<f32>;
@group(0) @binding(5) var<storage, read_write> SV: array<f32>;
@group(0) @binding(6) var<storage, read_write> YV: array<f32>;`, `
  SV[i] = PN[i] - PO[i];
  YV[i] = GN[i] - GO[i];`);
}

// design-part reductions
export const designReduce = {
  // c0 = (vol term, perimeter term, sum phi, 0)
  objective: {
    bindings: [{ name: 'PHI' }],
    expr: `
  ${lapCode('PHI')}
  var edge = 0.0;
  if (ex + 1u < P.nex) { let d = ce - PHI[i + 1u]; edge += d * d; }
  if (ey + 1u < P.ney) { let d = ce - PHI[i + P.nex]; edge += d * d; }
  c0 = vec4f(P.nun * ce, P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps), ce, 0.0);`,
  },
  // majorizer values for the 4 candidates (c0) and the current design (c1.x)
  mmEval: {
    bindings: [{ name: 'PHI' }, { name: 'AE' }, { name: 'CAND', type: 'vec4f' }, { name: 'LIN' }],
    expr: `
  let ex = i % P.nex; let ey = i / P.nex;
  let a = AE[i];
  let cv = CAND[i];
  var ec = vec4f(Ei(cv.x), Ei(cv.y), Ei(cv.z), Ei(cv.w));
  var edge = vec4f(0.0);
  if (ex + 1u < P.nex) { let d = cv - CAND[i + 1u]; edge += d * d; }
  if (ey + 1u < P.ney) { let d = cv - CAND[i + P.nex]; edge += d * d; }
  let ps = vec4f(psi(cv.x), psi(cv.y), psi(cv.z), psi(cv.w));
  c0 = a / ec + P.nun * cv + P.gamn * (0.5 * P.eps * edge + ps / P.eps) + LIN[i] * cv;
  let p = PHI[i];
  var e1 = 0.0;
  if (ex + 1u < P.nex) { let d = p - PHI[i + 1u]; e1 += d * d; }
  if (ey + 1u < P.ney) { let d = p - PHI[i + P.nex]; e1 += d * d; }
  c1 = vec4f(a / Ei(p) + P.nun * p + P.gamn * (0.5 * P.eps * e1 + psi(p) / P.eps) + LIN[i] * p, 0.0, 0.0, 0.0);`,
  },
};

// ---------------------------------------------------------------------------
// 4-color nodal block Gauss-Seidel smoother (same-color nodes share no element)
// BI: per-node inverse of the 2x2 diagonal block (4 floats, masked at level 0)
// ---------------------------------------------------------------------------
export function gsShader(level0) {
  return `
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> BI: array<vec4f>;
` + opCommon(level0).replace('struct Prm { nex: u32, ney: u32, omega: f32, pad: u32 };', 'struct Prm { nex: u32, ney: u32, omega: f32, color: u32 };') + `
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let k = g.x + g.y * nw.x * ${WG}u;
  let cx = P.color % 2u; let cy = P.color / 2u;
  let nnx = P.nex + 1u; let nny = P.ney + 1u;
  let ncx = (nnx - cx + 1u) / 2u; let ncy = (nny - cy + 1u) / 2u;
  if (k >= ncx * ncy) { return; }
  let ix = cx + 2u * (k % ncx); let iy = cy + 2u * (k / ncx);
  let node = iy * nnx + ix;
  let a = applyNode(i32(ix), i32(iy));
  let i = 2u * node;
  let r = vec2f(B[i] - a.x, B[i + 1u] - a.y);
  let bi = BI[node];
  let d = vec2f(bi.x * r.x + bi.y * r.y, bi.z * r.x + bi.w * r.y) * P.omega;
  X[i] += d.x * fr(i); X[i + 1u] += d.y * fr(i + 1u);
}`;
}

export function blockInvShader(level0) {
  return `
struct Prm { nex: u32, ney: u32, omega: f32, pad: u32 };
@group(0) @binding(0) var<uniform> P: Prm;
@group(0) @binding(1) var<storage, read_write> BI: array<vec4f>;
${level0 ? `
@group(0) @binding(5) var<storage, read> E: array<f32>;
@group(0) @binding(6) var<storage, read> K0: array<f32>;
@group(0) @binding(7) var<storage, read> FR: array<f32>;
fn km(e: u32, r: u32, c: u32) -> f32 { return E[e] * K0[r * 8u + c]; }
fn fr(i: u32) -> f32 { return FR[i]; }
` : `
@group(0) @binding(5) var<storage, read> KE: array<f32>;
fn km(e: u32, r: u32, c: u32) -> f32 { return KE[e * 64u + r * 8u + c]; }
fn fr(i: u32) -> f32 { return 1.0; }
`}
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let node = g.x + g.y * nw.x * ${WG}u;
  let nnx = P.nex + 1u;
  if (node >= nnx * (P.ney + 1u)) { return; }
  let ix = i32(node % nnx); let iy = i32(node / nnx);
  let nex = i32(P.nex); let ney = i32(P.ney);
  var a = 0.0; var b = 0.0; var c = 0.0;
  for (var k = 0; k < 4; k++) {
    var ex = ix; var ey = iy;
    if (k == 1 || k == 2) { ex = ix - 1; }
    if (k == 2 || k == 3) { ey = iy - 1; }
    if (ex < 0 || ey < 0 || ex >= nex || ey >= ney) { continue; }
    let e = u32(ey * nex + ex);
    let r = u32(2 * k);
    a += km(e, r, r); b += km(e, r, r + 1u); c += km(e, r + 1u, r + 1u);
  }
  let i = 2u * node;
  let mx = fr(i); let my = fr(i + 1u);
  // masked block: fixed dofs decoupled
  b = b * mx * my;
  if (mx < 0.5) { a = 1.0; }
  if (my < 0.5) { c = 1.0; }
  let det = a * c - b * b;
  var inv = vec4f(0.0);
  if (det > 1e-12 * max(a * c, 1e-30) && a > 0.0) { inv = vec4f(c, -b, -b, a) / det; }
  else { inv = vec4f(select(0.0, 1.0 / a, a > 1e-30), 0.0, 0.0, select(0.0, 1.0 / c, c > 1e-30)); }
  BI[node] = inv * vec4f(mx, mx * my, mx * my, my);
}`;
}

// distributed vertical load on a horizontal segment of nodes [ix0, ix1] x {iy}
export function loadShader() {
  return `
struct U { nnx: u32, nny: u32, ix0: u32, ix1: u32, iy: u32, fy: f32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> F: array<f32>;
@group(0) @binding(2) var<storage, read> FR: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let n = g.x + g.y * nw.x * ${WG}u;
  if (n >= P.nnx * P.nny) { return; }
  let ix = n % P.nnx; let iy = n / P.nnx;
  let on = iy == P.iy && ix >= P.ix0 && ix <= P.ix1;
  F[2u * n] = 0.0;
  F[2u * n + 1u] = select(0.0, P.fy, on) * FR[2u * n + 1u];
}`;
}

// passive solid pad under a load: phi = 1 on elements [ex0,ex1) x [ey0,ey1) (a fixed, non-design region; empty if ex0 >= ex1)
export function padShader() {
  return `
struct U { nex: u32, ney: u32, ex0: u32, ex1: u32, ey0: u32, ey1: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let e = g.x + g.y * nw.x * ${WG}u;
  if (e >= P.nex * P.ney) { return; }
  let ex = e % P.nex; let ey = e / P.nex;
  if (ex >= P.ex0 && ex < P.ex1 && ey >= P.ey0 && ey < P.ey1) { PHI[e] = 1.0; }
}`;
}

// candidates along a given direction D (e.g. a prolongated coarse correction): CAND_k = clamp(phi + s_k D)
export function dirCandShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> CAND: array<vec4f>;`, `
  CAND[i] = clamp(vec4f(PHI[i]) + vec4f(1.0, 0.5, 0.25, 0.125) * D[i], vec4f(0.0), vec4f(1.0));`);
}

// ---------------------------------------------------------------------------
// Helmholtz-preconditioned design step: solve (H + c L) d = -g with a scalar cell-centered multigrid
//   H: per-element curvature bound of the separable part (compliance bound + double well), c = gamma_n * eps
// ---------------------------------------------------------------------------
export function designPrepShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<f32>;
@group(0) @binding(3) var<storage, read> LIN: array<f32>;
@group(0) @binding(4) var<storage, read_write> B: array<f32>;
@group(0) @binding(5) var<storage, read_write> HD: array<f32>;`, `
  ${lapCode('PHI')}
  let a = AE[i];
  let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
  let gm = -a * de / (e * e) + P.nun + P.gamn * (P.eps * lap + dpsi(ce) / P.eps) + LIN[i];
  let hc = a * (2.0 * de * de / (e * e * e) + abs(d2e) / (e * e));
  B[i] = -gm;
  HD[i] = hc + P.gamn * 2.0 / P.eps + 1e-30;`);
}

const smStruct = `struct U { nex: u32, ney: u32, c: f32, omega: f32 };`;
function smHead(extra) {
  return `
${smStruct}
@group(0) @binding(0) var<uniform> P: U;
${extra}
fn nbr(i: u32) -> vec2f { // (sum of neighbor values of X, neighbor count)
  let ex = i % P.nex; let ey = i / P.nex;
  var s = 0.0; var n = 0.0;
  if (ex > 0u) { s += X[i - 1u]; n += 1.0; }
  if (ex + 1u < P.nex) { s += X[i + 1u]; n += 1.0; }
  if (ey > 0u) { s += X[i - P.nex]; n += 1.0; }
  if (ey + 1u < P.ney) { s += X[i + P.nex]; n += 1.0; }
  return vec2f(s, n);
}`;
}
const smMain = body => `
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.nex * P.ney) { return; }
  ${body}
}`;
// mode: 'jac' Y = X + w (B - A X)/diag ; 'jac0' Y = w B/diag ; 'res' Y = B - A X
export function scalarOpShader(mode) {
  const decl = `
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> HD: array<f32>;`;
  if (mode === 'jac0') return `
${smStruct}
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> B: array<f32>;
@group(0) @binding(4) var<storage, read> HD: array<f32>;
` + smMain(`
  let ex = i % P.nex; let ey = i / P.nex;
  var n = 0.0;
  if (ex > 0u) { n += 1.0; } if (ex + 1u < P.nex) { n += 1.0; } if (ey > 0u) { n += 1.0; } if (ey + 1u < P.ney) { n += 1.0; }
  Y[i] = P.omega * B[i] / (HD[i] + P.c * n);`);
  return smHead(decl) + smMain(`
  let sn = nbr(i);
  let ax = HD[i] * X[i] + P.c * (sn.y * X[i] - sn.x);
  ${mode === 'res' ? 'Y[i] = B[i] - ax;' : 'Y[i] = X[i] + P.omega * (B[i] - ax) / (HD[i] + P.c * sn.y);'}`);
}
// coarse cell = sum of its 4 children (used for both residual and H)
export function scalarRestrictShader() {
  return `
struct U { nexc: u32, neyc: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> F: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let e = g.x + g.y * nw.x * ${WG}u;
  if (e >= P.nexc * P.neyc) { return; }
  let cx = e % P.nexc; let cy = e / P.nexc; let nf = 2u * P.nexc;
  let f0 = (2u * cy) * nf + 2u * cx;
  C[e] = F[f0] + F[f0 + 1u] + F[f0 + nf] + F[f0 + nf + 1u];
}`;
}
export function scalarProlongShader() {
  return `
struct U { nexf: u32, neyf: u32, p0: u32, p1: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> C: array<f32>;
@group(0) @binding(2) var<storage, read_write> F: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let e = g.x + g.y * nw.x * ${WG}u;
  if (e >= P.nexf * P.neyf) { return; }
  let fx = e % P.nexf; let fy = e / P.nexf;
  F[e] += C[(fy / 2u) * (P.nexf / 2u) + fx / 2u];
}`;
}
// candidates along D with the MM step ladder: CAND_k = clamp(phi + clamp(s_k D, -mv, mv))
export function dirLadderShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> CAND: array<vec4f>;
@group(0) @binding(4) var<storage, read> S: array<f32>;`, `
  let s = vec4f(P.s0, P.s1, P.s2, P.s3) * S[${126}u]; // adaptive step scale (trust-region-like), see mmSelect
  CAND[i] = clamp(vec4f(PHI[i]) + clamp(s * D[i], vec4f(-P.mv), vec4f(P.mv)), vec4f(0.0), vec4f(1.0));`);
}

// ---------------------------------------------------------------------------
// Symmetric-filtered trust-region preconditioner: d = -K D^-1 K g
//   K = (I - w L_y)^m (I - w L_x)^m  (exact SPD Neumann diffusion)
//   D_i = h_base + |Kg_i| / tau      (positive diagonal curvature/trust-region)
// ---------------------------------------------------------------------------
export function sdsGradShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<f32>;
@group(0) @binding(3) var<storage, read> LIN: array<f32>;
@group(0) @binding(4) var<storage, read_write> G: array<f32>;`, `
  ${lapCode('PHI')}
  let a = AE[i];
  let e = Ei(ce); let de = dEi(ce);
  G[i] = -a * de / (e * e) + P.nun + P.gamn * (P.eps * lap + dpsi(ce) / P.eps) + LIN[i];`);
}

// 1D symmetric Neumann diffusion pass: Y = (I - w L_axis) X, axis=0 (x) or 1 (y)
export function diff1dShader(axis) {
  return `
struct U { nex: u32, ney: u32, w: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(${WG})
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let i = g.x + g.y * nw.x * ${WG}u;
  if (i >= P.nex * P.ney) { return; }
  let ex = i % P.nex; let ey = i / P.nex;
  let c = X[i];
  var acc = 0.0;
  ${axis === 0 ? `
  if (ex > 0u) { acc += X[i - 1u] - c; }
  if (ex + 1u < P.nex) { acc += X[i + 1u] - c; }
  ` : `
  if (ey > 0u) { acc += X[i - P.nex] - c; }
  if (ey + 1u < P.ney) { acc += X[i + P.nex] - c; }
  `}
  Y[i] = c + P.w * acc;
}`;
}

export function sdsScaleShader() {
  return elemKernel(`
@group(0) @binding(1) var<storage, read> KG: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> PHI: array<f32>;`, `
  let v = KG[i];
  let ce = PHI[i];
  let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 0.35);
  let h = P.gamn * dw / P.eps + abs(v) / max(P.mv, 1e-4) + 1e-30;
  Y[i] = -v / h;`);
}
