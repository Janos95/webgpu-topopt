// Solver kernel family 'regupd'.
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
@group(0) @binding(1) var<storage, read_write> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> PHISAVE: array<f32>;
@group(0) @binding(3) var<storage, read_write> REG: array<u32>;

fn primHitNonRibbon(pr: Prim, p: vec3f) -> bool {
  let kind = pr.info.x;
  if (kind == 1u) {
    return all(p >= pr.a.xyz) && all(p <= pr.b.xyz);
  } else if (kind == 3u) {
    let ab = pr.b.xyz - pr.a.xyz;
    let len2 = dot(ab, ab);
    var u = 0.0;
    if (len2 > 1e-12) { u = clamp(dot(p - pr.a.xyz, ab) / len2, 0.0, 1.0); }
    let q = p - (pr.a.xyz + u * ab);
    return dot(q, q) <= pr.a.w * pr.a.w;
  } else if (kind == 4u) {
    let q = p - pr.a.xyz;
    return dot(q, q) <= pr.a.w * pr.a.w;
  }
  return false;
}

fn evalCell(ex: u32, ey: u32, ez: u32, py: f32, pz: f32, maskLo: u32, maskHi: u32) -> u32 {
  let px = (f32(ex) + 0.5) * R.h;
  let p = vec3f(px, py, pz);
  // Pass 1: find closest ribbon segment in XZ (gives seamless constant-thickness joints on slopes & curves)
  var bestD2 = 1e30;
  var bestY = 0.0;
  var bestHw = 0.0;
  var bestThick = 0.0;
  var bestRibRole = 0u;
  var bestRibIdx = 0u;
  var bestRibExtra = 0u;
  var hasRib = false;
  for (var half = 0u; half < 2u; half++) {
    var m = select(maskLo, maskHi, half == 1u);
    let base = half * 32u;
    while (m != 0u) {
      let b = countTrailingZeros(m);
      m &= (m - 1u);
      let k = base + b;
      let pr = R.prims[k];
      if (pr.info.x != 2u) { continue; }
      let dx = pr.b.x - pr.a.x;
      let dz = pr.b.z - pr.a.z;
      let len2 = dx * dx + dz * dz;
      var u = 0.0;
      if (len2 > 1e-12) {
        u = clamp(((px - pr.a.x) * dx + (pz - pr.a.z) * dz) / len2, 0.0, 1.0);
      }
      let cx = pr.a.x + u * dx;
      let cz = pr.a.z + u * dz;
      let d2 = (px - cx) * (px - cx) + (pz - cz) * (pz - cz);
      if (d2 < bestD2) {
        bestD2 = d2;
        bestY = pr.a.y + u * (pr.b.y - pr.a.y);
        bestHw = pr.a.w;
        bestThick = pr.b.w;
        bestRibRole = pr.info.y;
        bestRibIdx = k;
        bestRibExtra = pr.info.w;
        hasRib = true;
      }
    }
  }
  var ribHit = false;
  var ribOutRole = 0u;
  if (hasRib) {
    let thick = max(1, i32(round(bestThick / R.h)));
    let iyTop = clamp(i32(round(bestY / R.h)), thick, i32(R.ney));
    let iey = i32(ey);
    if (bestD2 <= bestHw * bestHw && iey >= iyTop - thick && iey < iyTop) {
      ribHit = true;
      ribOutRole = bestRibRole;
    } else {
      let hrCells = i32(bestRibExtra & 0xffffu);
      if (hrCells > 0 && iey >= iyTop && iey < iyTop + hrCells) {
        let hrFracU = bestRibExtra >> 16u;
        let hrW = bestHw * select(1.0, f32(hrFracU) * 0.001, hrFracU > 0u);
        if (bestD2 <= hrW * hrW) {
          ribHit = true;
          ribOutRole = 2u;
        }
      }
    }
  }
  // Pass 2: painter's-order evaluation of non-ribbon primitives relative to bestRibIdx
  var codeBefore = 0u;
  var codeAfter = 0u;
  for (var half = 0u; half < 2u; half++) {
    var m = select(maskLo, maskHi, half == 1u);
    let base = half * 32u;
    while (m != 0u) {
      let b = countTrailingZeros(m);
      m &= (m - 1u);
      let k = base + b;
      let pr = R.prims[k];
      if (pr.info.x == 2u) { continue; }
      if (primHitNonRibbon(pr, p)) {
        if (!ribHit || k < bestRibIdx) { codeBefore = pr.info.y; }
        else { codeAfter = pr.info.y; }
      }
    }
  }
  var res = select(codeBefore, ribOutRole, ribHit);
  if (codeAfter != 0u) { res = codeAfter; }
  return res;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let w = g.x + g.y * nw.x * 256u;
  let wordsX = R.nex >> 4u;
  let totalW = wordsX * R.ney * R.nez;
  if (w >= totalW) { return; }
  let wx = w % wordsX;
  let ey = (w / wordsX) % R.ney;
  let ez = w / (wordsX * R.ney);
  let ex0 = wx << 4u;
  let oldWord = REG[w];
  let py = (f32(ey) + 0.5) * R.h;
  let pz = (f32(ez) + 0.5) * R.h;
  let xLo = (f32(ex0) + 0.5) * R.h;
  let xHi = (f32(ex0 + 15u) + 0.5) * R.h;
  let inGlobal = (R.count > 0u) &&
    py >= R.aabbMin.y && py <= R.aabbMax.y &&
    pz >= R.aabbMin.z && pz <= R.aabbMax.z &&
    xHi >= R.aabbMin.x && xLo <= R.aabbMax.x;
  if (!inGlobal && oldWord == 0u) { return; }
  var maskLo = 0u;
  var maskHi = 0u;
  if (inGlobal) {
    let n = min(R.count, 64u);
    for (var k = 0u; k < n; k++) {
      let pr = R.prims[k];
      let kind = pr.info.x;
      var ov = false;
      if (kind == 1u) {
        ov = py >= pr.a.y && py <= pr.b.y && pz >= pr.a.z && pz <= pr.b.z && xHi >= pr.a.x && xLo <= pr.b.x;
      } else if (kind == 2u) {
        let hrCells = f32(pr.info.w & 0xffffu);
        let hrFracU = pr.info.w >> 16u;
        let hrMul = max(1.0, select(1.0, f32(hrFracU) * 0.001, hrFracU > 0u));
        let hw = pr.a.w * hrMul + R.h;
        let y0 = min(pr.a.y, pr.b.y) - pr.b.w - 2.0 * R.h;
        let y1 = max(pr.a.y, pr.b.y) + (hrCells + 2.0) * R.h;
        ov = py >= y0 && py <= y1 &&
             pz >= min(pr.a.z, pr.b.z) - hw && pz <= max(pr.a.z, pr.b.z) + hw &&
             xHi >= min(pr.a.x, pr.b.x) - hw && xLo <= max(pr.a.x, pr.b.x) + hw;
      } else if (kind == 3u) {
        let r = pr.a.w;
        ov = py >= min(pr.a.y, pr.b.y) - r && py <= max(pr.a.y, pr.b.y) + r &&
             pz >= min(pr.a.z, pr.b.z) - r && pz <= max(pr.a.z, pr.b.z) + r &&
             xHi >= min(pr.a.x, pr.b.x) - r && xLo <= max(pr.a.x, pr.b.x) + r;
      } else if (kind == 4u) {
        let r = pr.a.w;
        ov = abs(py - pr.a.y) <= r && abs(pz - pr.a.z) <= r && xHi >= pr.a.x - r && xLo <= pr.a.x + r;
      }
      if (ov) {
        if (k < 32u) { maskLo |= (1u << k); }
        else { maskHi |= (1u << (k - 32u)); }
      }
    }
  }
  if (maskLo == 0u && maskHi == 0u && oldWord == 0u) { return; }
  let hasAny = (maskLo != 0u || maskHi != 0u);
  let rowBase = (ez * R.ney + ey) * R.nex + ex0;
  var newWord = 0u;
  for (var c = 0u; c < 16u; c++) {
    let oldCode = (oldWord >> (c * 2u)) & 3u;
    var newCode = 0u;
    if (hasAny) {
      newCode = evalCell(ex0 + c, ey, ez, py, pz, maskLo, maskHi);
    }
    newWord |= (newCode << (c * 2u));
    let cellIdx = rowBase + c;
    if (R.initOnly != 0u) {
      if (newCode != 0u) {
        PHI[cellIdx] = select(0.0, 1.0, newCode == 1u);
        PHISAVE[cellIdx] = 0.0;
      }
    } else {
      if (oldCode == 0u && newCode != 0u) {
        PHISAVE[cellIdx] = PHI[cellIdx];
        PHI[cellIdx] = select(0.0, 1.0, newCode == 1u);
      } else if (oldCode != 0u && newCode == 0u) {
        PHI[cellIdx] = PHISAVE[cellIdx];
      } else if (oldCode != 0u && newCode != 0u && oldCode != newCode) {
        PHI[cellIdx] = select(0.0, 1.0, newCode == 1u);
      }
    }
  }
  if (newWord != oldWord || R.initOnly != 0u) {
    REG[w] = newWord;
  }
}
