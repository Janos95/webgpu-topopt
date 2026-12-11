// Solver kernel family 'gradbx'. Flags: MASK (0 | 1 | 2).
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<u32>;
@group(0) @binding(3) var<storage, read_write> OUT: array<u32>;
@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;
#if TMASK
// SKIP (blurmask.wgsl): 1 = no active design tile within reach of this workgroup's cells. In an update whose design
// step runs on the active tiles (SW[210]) such a workgroup does nothing, provided its sums in PART still hold
// (CN[9]): they do while the design has changed only on the tiles of this active set since the workgroup last ran.
// The update program sets CN[9] after a design step on the tiles and clears it after one on the whole grid and
// whenever the active set is rebuilt, so that the update after any of these runs every workgroup once.
@group(0) @binding(9) var<storage, read> SKIP: array<u32>;
@group(0) @binding(10) var<storage, read> SW: array<f32>;
@group(0) @binding(11) var<storage, read> CN: array<u32>;
#endif
#if MASK == 1
struct PadU { x0: u32, x1: u32, y0: u32, y1: u32, z0: u32, z1: u32, en: u32, p0: u32 };
@group(0) @binding(8) var<uniform> PAD: PadU;
#endif
#if MASK == 2
@group(0) @binding(8) var<storage, read> REG: array<u32>;
#endif
#if MASK != 0
fn inPad(ex: u32, ey: u32, ez: u32) -> bool {
#endif
#if MASK == 1
  return PAD.en != 0u && ex >= PAD.x0 && ex <= PAD.x1 && ey >= PAD.y0 && ey <= PAD.y1 && ez >= PAD.z0 && ez <= PAD.z1;
#endif
#if MASK == 2
  let idx = (ez * P.ney + ey) * P.nex + ex;
  return ((REG[idx >> 4u] >> ((idx & 15u) * 2u)) & 3u) != 0u;
#endif
#if MASK != 0
}
#endif

fn Ei(x: f32) -> f32 { let t = max(x, 0.0); return P.emin + (t * t) * (P.e0 - P.emin); }

fn dEi(x: f32) -> f32 { let t = max(x, 0.0); return 2.0 * t * (P.e0 - P.emin); }

fn d2Ei(x: f32) -> f32 { return select(0.0, 2.0 * (P.e0 - P.emin), x > 0.0); }

fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }

fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }
#include "solver/inc/f16.wgsl"
#include "solver/inc/element_energy_store.wgsl"
const KW_0: f32 = 0.251757875;
const KW_1: f32 = 0.207842304;
const KW_2: f32 = 0.115494912;
const KW_3: f32 = 0.0413614080;
const KW_4: f32 = 0.00862617600;
const KW_5: f32 = 0.000796262400;

fn reflectIdx(idx: i32, lim: i32) -> u32 {
  var q = idx;
  loop {
    if (q < 0) { q = -1 - q; }
    else if (q >= lim) { q = 2 * lim - 1 - q; }
    else { break; }
  }
  return u32(q);
}
var<workgroup> shG: array<f32, 266>;
var<workgroup> shR0: array<f32, 256>;
var<workgroup> shR1: array<f32, 256>;
var<workgroup> shR2: array<f32, 256>;
var<workgroup> shR3: array<f32, 256>;

fn gradAt(ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
#if MASK != 0
  if (inPad(ex, ey, ez)) { return 0.0; }
#endif
  let i = ez * sxy + ey * P.nex + ex;
  let ce = PHI[i];
  var lap = 0.0;
  if (ex > 0u) { lap += ce - PHI[i - 1u]; }
  if (ex + 1u < P.nex) { lap += ce - PHI[i + 1u]; }
  if (ey > 0u) { lap += ce - PHI[i - P.nex]; }
  if (ey + 1u < P.ney) { lap += ce - PHI[i + P.nex]; }
  if (ez > 0u) { lap += ce - PHI[i - sxy]; }
  if (ez + 1u < P.nez) { lap += ce - PHI[i + sxy]; }
  let e = Ei(ce); let de = dEi(ce);
  return -loadAE(ex, ey, ez, sxy) * de / (e * e) + 2.0 * P.nun * ce + P.gamn * (P.eps * lap + dpsi(ce) / P.eps);
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x;
  let bx = wid.x * 256u;
  let ey = wid.y;
  if (ey >= P.ney || bx >= P.nex) { return; }
#if TMASK
  if (SW[210u] > 0.5 && CN[9] != 0u && SKIP[(wid.z * P.ney + wid.y) * ((P.nex + 255u) / 256u) + wid.x] != 0u) { return; }
#endif
  let tileW = min(256u, P.nex - bx);
  let bz0 = wid.z * ${BZ_DESIGN_U};
  let bz1 = min(bz0 + ${BZ_DESIGN_U}, P.nez);
  let sxy = P.nex * P.ney;
  var accVol = 0.0; var accPer = 0.0; var accChi = 0.0; var accPhi = 0.0;
  var outEven = 0.0;
  for (var ez = bz0; ez < bz1; ez++) {
    let rowBase = ez * sxy + ey * P.nex;
    if (lx < tileW) {
      let ex = bx + lx;
      let i = rowBase + ex;
      let ce = PHI[i];
      var lap = 0.0;
      var edge = 0.0;
      if (ex > 0u) { lap += ce - PHI[i - 1u]; }
      if (ex + 1u < P.nex) { let d = ce - PHI[i + 1u]; lap += d; edge += d * d; }
      if (ey > 0u) { lap += ce - PHI[i - P.nex]; }
      if (ey + 1u < P.ney) { let d = ce - PHI[i + P.nex]; lap += d; edge += d * d; }
      if (ez > 0u) { lap += ce - PHI[i - sxy]; }
      if (ez + 1u < P.nez) { let d = ce - PHI[i + sxy]; lap += d; edge += d * d; }
      let e = Ei(ce); let de = dEi(ce);
      let gRaw = -loadAE(ex, ey, ez, sxy) * de / (e * e) + 2.0 * P.nun * ce + P.gamn * (P.eps * lap + dpsi(ce) / P.eps);
#if MASK == 0
      shG[lx + 5u] = gRaw;
#else
      shG[lx + 5u] = select(gRaw, 0.0, inPad(ex, ey, ez));
#endif
      let ce2 = ce * ce;
      accVol += P.nun * ce2;
      accPer += P.gamn * (0.5 * P.eps * edge + psi(ce) / P.eps);
      accChi += ce2;
      accPhi += ce;
    }
    if (lx < 10u) {
      let t = select(lx, tileW + lx, lx >= 5u);
      let rx = reflectIdx(i32(bx) + i32(t) - 5, i32(P.nex));
      shG[t] = gradAt(rx, ey, ez, sxy);
    }
    workgroupBarrier();
    if (lx < tileW) {
      let c = lx + 5u;
      let blurred = KW_0 * shG[c] + KW_1 * (shG[c - 1u] + shG[c + 1u]) + KW_2 * (shG[c - 2u] + shG[c + 2u]) + KW_3 * (shG[c - 3u] + shG[c + 3u]) + KW_4 * (shG[c - 4u] + shG[c + 4u]) + KW_5 * (shG[c - 5u] + shG[c + 5u]);
      if ((ez & 1u) == 0u) {
        outEven = blurred;
      } else {
        OUT[(ez >> 1u) * sxy + ey * P.nex + bx + lx] = pack2f16(outEven, blurred, ${G_SCALE});
      }
    }
    workgroupBarrier();
  }
  shR0[lx] = accVol; shR1[lx] = accPer; shR2[lx] = accChi; shR3[lx] = accPhi;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lx < s) {
      shR0[lx] += shR0[lx + s];
      shR1[lx] += shR1[lx + s];
      shR2[lx] += shR2[lx + s];
      shR3[lx] += shR3[lx + s];
    }
    workgroupBarrier();
  }
  if (lx == 0u) {
    let wgIdx = (wid.z * nwg.y + wid.y) * nwg.x + wid.x;
    PART[wgIdx] = vec4f(shR0[0], shR1[0], shR2[0], shR3[0]);
  }
}
