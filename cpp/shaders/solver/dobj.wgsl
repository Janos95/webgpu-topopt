// Solver kernel family 'dobj'.
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read_write> PART: array<vec4f>;

fn Ei(x: f32) -> f32 { let t = max(x, 0.0); return P.emin + (t * t) * (P.e0 - P.emin); }

fn dEi(x: f32) -> f32 { let t = max(x, 0.0); return 2.0 * t * (P.e0 - P.emin); }

fn d2Ei(x: f32) -> f32 { return select(0.0, 2.0 * (P.e0 - P.emin), x > 0.0); }

fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }

fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }
var<workgroup> shP: array<f32, 578>;
var<workgroup> shRed: array<vec4f, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = wid.x * 16u; let by = wid.y * 16u;
  let bz0 = wid.z * ${BZ_DESIGN_U}; let bz1 = min(bz0 + ${BZ_DESIGN_U}, P.nez);
  let ex = bx + lx; let ey = by + ly;
  let validXY = (ex < P.nex && ey < P.ney);
  let sxy = P.nex * P.ney;
  for (var t = lidx; t < 289u; t += 256u) {
    let tx = bx + (t % 17u); let ty = by + (t / 17u);
    shP[t] = select(0.0, PHI[bz0 * sxy + ty * P.nex + tx], tx < P.nex && ty < P.ney && bz0 < P.nez);
  }
  workgroupBarrier();
  var acc = vec4f(0.0);
  var curSlot = 0u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let ezN = ez + 1u;
    for (var t = lidx; t < 289u; t += 256u) {
      let tx = bx + (t % 17u); let ty = by + (t / 17u);
      shP[nxtOff + t] = select(0.0, PHI[ezN * sxy + ty * P.nex + tx], tx < P.nex && ty < P.ney && ezN < P.nez);
    }
    workgroupBarrier();
    if (validXY) {
      let c = curOff + ly * 17u + lx;
      let ce = shP[c];
      var edge = 0.0;
      if (ex + 1u < P.nex) { let d = ce - shP[c + 1u]; edge += d * d; }
      if (ey + 1u < P.ney) { let d = ce - shP[c + 17u]; edge += d * d; }
      if (ezN < P.nez) { let d = ce - shP[nxtOff + ly * 17u + lx]; edge += d * d; }
      let ce2 = ce * ce;
      acc += vec4f(P.nun * ce2, P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps), ce2, ce);
    }
    workgroupBarrier();
    curSlot = nxtSlot;
  }
  shRed[lidx] = acc;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (lidx < st) { shRed[lidx] += shRed[lidx + st]; }
    workgroupBarrier();
  }
  if (lidx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = shRed[0];
  }
}
