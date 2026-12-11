// Solver kernel family 'loadmap'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct Prim {
  a: vec4f,
  b: vec4f,
  info: vec4u,
};

struct RegionU {
  nex: u32, ney: u32, nez: u32, count: u32,
  h: f32, initOnly: u32, nnx: u32, nny: u32,
  aabbMin: vec4f,
  aabbMax: vec4f,
  prims: array<Prim, 64>,
};
@group(0) @binding(0) var<uniform> R: RegionU;
@group(0) @binding(1) var<storage, read> MASK: array<u32>;
@group(0) @binding(2) var LOAD_TEX: texture_storage_2d<r32uint, write>;
@group(0) @binding(3) var<storage, read_write> PART: array<vec4f>;
var<workgroup> sh: array<vec2f, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lidx = lid.y * 16u + lid.x;
  let ix = wid.x * 16u + lid.x;
  let iz = wid.y * 16u + lid.y;
  let nnx = R.nex + 1u;
  let nny = R.ney + 1u;
  let nnz = R.nez + 1u;
  var cFree = 0.0;
  var cTot = 0.0;
  if (ix < nnx && iz < nnz) {
    let qx = f32(ix) * R.h;
    let qz = f32(iz) * R.h;
    var bestD2 = 1e30;
    var bestY = 0.0;
    var bestHw = 0.0;
    var bestThick = 0.0;
    var hasRib = false;
    let n = min(R.count, 64u);
    for (var k = 0u; k < n; k++) {
      let pr = R.prims[k];
      if (pr.info.x != 2u || (pr.info.z & 1u) == 0u) { continue; }
      let dx = pr.b.x - pr.a.x;
      let dz = pr.b.z - pr.a.z;
      let len2 = dx * dx + dz * dz;
      var u = 0.0;
      if (len2 > 1e-12) {
        u = clamp(((qx - pr.a.x) * dx + (qz - pr.a.z) * dz) / len2, 0.0, 1.0);
      }
      let cx = pr.a.x + u * dx;
      let cz = pr.a.z + u * dz;
      let d2 = (qx - cx) * (qx - cx) + (qz - cz) * (qz - cz);
      if (d2 < bestD2) {
        bestD2 = d2;
        bestY = pr.a.y + u * (pr.b.y - pr.a.y);
        bestHw = pr.a.w;
        bestThick = pr.b.w;
        hasRib = true;
      }
    }
    let loadR = max(bestHw - 0.5 * R.h, 0.5 * R.h);
    if (hasRib && bestD2 <= loadR * loadR) {
      let thick = max(1, i32(round(bestThick / R.h)));
      let iyTop = u32(clamp(i32(round(bestY / R.h)), thick, i32(R.ney)));
      textureStore(LOAD_TEX, vec2u(ix, iz), vec4u(iyTop + 1u, 0u, 0u, 0u));
      let ms = (nnx + 7u) >> 3u;
      let mw = MASK[(iz * nny + iyTop) * ms + (ix >> 3u)];
      let freeY = (mw >> ((ix & 7u) * 4u + 1u)) & 1u;
      cFree = f32(freeY);
      cTot = 1.0;
    } else {
      textureStore(LOAD_TEX, vec2u(ix, iz), vec4u(0u));
    }
  }
  sh[lidx] = vec2f(cFree, cTot);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lidx < s) { sh[lidx] += sh[lidx + s]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    PART[wid.y * nwg.x + wid.x] = vec4f(sh[0].x, sh[0].y, 0.0, 0.0);
  }
}
