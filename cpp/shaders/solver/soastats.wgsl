// Solver kernel family 'soastats'. Flags: RIBBON.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct GridU {
  nex: u32, ney: u32, nez: u32, nnx: u32,
  nny: u32, nnz: u32, stride: u32, nPlane: u32,
};
@group(0) @binding(0) var<uniform> P: GridU;
@group(0) @binding(1) var<storage, read_write> PART: array<vec4f>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read> R: array<f32>;
@group(0) @binding(4) var<storage, read> MASK: array<u32>;
#if RIBBON
@group(0) @binding(5) var<storage, read> S: array<f32>;
#endif

struct LoadU {
#if !RIBBON
  nnx: u32, nny: u32, nnz: u32, iy: u32,
#else
  nnx: u32, nny: u32, nnz: u32, iy0: u32,
#endif
  ix0: u32, ix1: u32, iz0: u32, iz1: u32,
#if !RIBBON
  fy: f32, p0: u32, p1: u32, p2: u32,
#else
  fy: f32, iy1: u32, p1: u32, p2: u32,
#endif
};
@group(0) @binding(9) var<uniform> L: LoadU;
#if RIBBON
@group(0) @binding(10) var LOAD_TEX: texture_2d<u32>;
#endif

fn loadAt(ix: u32, iy: u32, iz: u32) -> vec3f {
#if !RIBBON
  let on = (iy == L.iy && ix >= L.ix0 && ix <= L.ix1 && iz >= L.iz0 && iz <= L.iz1);
  return vec3f(0.0, select(0.0, L.fy, on), 0.0);
#else
  if (iy < L.iy0 || iy > L.iy1 || ix < L.ix0 || ix > L.ix1 || iz < L.iz0 || iz > L.iz1) { return vec3f(0.0); }
  let code = textureLoad(LOAD_TEX, vec2u(ix, iz), 0).r;
  return vec3f(0.0, select(0.0, S[162u], code == iy + 1u), 0.0);
#endif
}
var<workgroup> sh: array<vec4f, 256>;

fn nodeMaskLocal(ix: u32, iy: u32, iz: u32) -> vec3f {
  let ms = (P.nnx + 7u) >> 3u;
  let w = MASK[(iz * P.nny + iy) * ms + (ix >> 3u)];
  let b = (w >> ((ix & 7u) * 4u)) & 7u;
  return vec3f(f32(b & 1u), f32((b >> 1u) & 1u), f32((b >> 2u) & 1u));
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let nn = P.nnx * P.nny * P.nnz;
  let nxy = P.nnx * P.nny;
  var acc = vec4f(0.0);
  let step = nw.x * 256u;
  for (var gid = wid.x * 256u + lid; gid < nn; gid += step) {
    let ix = gid % P.nnx;
    let iy = (gid / P.nnx) % P.nny;
    let iz = gid / nxy;
    let m = nodeMaskLocal(ix, iy, iz);
    let idx = (iz * P.nny + iy) * P.stride + ix;
    let v = vec3f(V[idx], V[idx + P.nPlane], V[idx + 2u * P.nPlane]) * m;
    let r = vec3f(R[idx], R[idx + P.nPlane], R[idx + 2u * P.nPlane]) * m;
    let f = loadAt(ix, iy, iz) * m;
    acc += vec4f(dot(f, v), dot(r, v), dot(r, r), 0.0);
  }
  sh[lid] = acc;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) { sh[lid] += sh[lid + s]; }
    workgroupBarrier();
  }
  if (lid == 0u) { PART[wid.x] = sh[0]; }
}
