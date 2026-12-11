// Solver kernel family 'sri'. Flags: MASK (0 | 1 | 2).
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct U { nex: u32, ney: u32, nez: u32, n: u32,
           emin: f32, e0: f32, nun: f32, gamn: f32,
           eps: f32, mv: f32, sbase: u32, s0: f32,
           s1: f32, s2: f32, s3: f32, gslot: u32,
           gmax: f32, ffslot: u32, smax: f32, p0: u32 };
@group(0) @binding(0) var<uniform> P: U;
@group(0) @binding(1) var<storage, read> PHI: array<f32>;
@group(0) @binding(2) var<storage, read> AE: array<u32>;
@group(0) @binding(3) var<storage, read> D: array<u32>;
@group(0) @binding(4) var<storage, read> S: array<f32>;
@group(0) @binding(5) var<storage, read_write> PHIOUT: array<f32>;
@group(0) @binding(6) var<storage, read_write> E: array<u32>;
@group(0) @binding(7) var<storage, read_write> E1: array<u32>;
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
var<workgroup> sh: array<f32, 972>;
var<workgroup> shPool: array<f32, 256>;

fn loadCell(gx: i32, gy: i32, gz: i32, bx: i32, by: i32, bz0: i32, bz1: i32, sxy: u32, step: f32) -> f32 {
  if (gx < 0 || gx >= i32(P.nex) || gy < 0 || gy >= i32(P.ney) || gz < 0 || gz >= i32(P.nez)) {
    return 0.0;
  }
  let idx = u32(gz) * sxy + u32(gy) * P.nex + u32(gx);
  let p = PHI[idx];
  if (step != 0.0) {
    let dp = unpack2x16float(D[(u32(gz) >> 1u) * sxy + u32(gy) * P.nex + u32(gx)]);
    let dv = select(dp.x, dp.y, (u32(gz) & 1u) != 0u) * ${D_INV_SCALE};
    return p + clamp(step * dv, -P.mv, P.mv);
  }
  return p;
}

#if SPARSE
@group(0) @binding(11) var TILES: texture_2d<u32>;
#endif
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
  let bx = i32(tw.x * 16u); let by = i32(tw.y * 16u);
  let bz0 = i32(tw.z * ${BZ_DESIGN_U}); let bz1 = min(bz0 + ${BZ_DESIGN}, i32(P.nez));
  let ex = bx + i32(lx); let ey = by + i32(ly);
  let validXY = (ex < i32(P.nex) && ey < i32(P.ney));
  let sxy = P.nex * P.ney;
  let ok = S[P.gslot] <= P.gmax * S[P.ffslot];
  let step = select(0.0, S[P.sbase + 6u], ok);
  let gq = P.gamn * P.eps;
  let gWell = P.gamn / P.eps;
  var eEven = 0.0;
  let nxc = P.nex >> 1u; let nyc = P.ney >> 1u; let sxyC = nxc * nyc; var poolEven = 0.0; var e1Even = 0.0;
  for (var t = lidx; t < 324u; t += 256u) {
    let gx = bx + i32(t % 18u) - 1;
    let gy = by + i32(t / 18u) - 1;
    sh[t] = loadCell(gx, gy, bz0 - 1, bx, by, bz0, bz1, sxy, step);
    sh[324u + t] = loadCell(gx, gy, bz0, bx, by, bz0, bz1, sxy, step);
  }
  workgroupBarrier();
  var prevSlot = 0u; var curSlot = 1u; var nxtSlot = 2u;
  for (var ez = bz0; ez < bz1; ez++) {
    let nxtOff = nxtSlot * 324u;
    for (var t = lidx; t < 324u; t += 256u) {
      let gx = bx + i32(t % 18u) - 1;
      let gy = by + i32(t / 18u) - 1;
      sh[nxtOff + t] = loadCell(gx, gy, ez + 1, bx, by, bz0, bz1, sxy, step);
    }
    workgroupBarrier();
    var eOut = 0.0;
    if (validXY) {
      let c = (ly + 1u) * 18u + (lx + 1u);
      let curOff = curSlot * 324u;
      let prevOff = prevSlot * 324u;
      let eIdx = u32(ez) * sxy + u32(ey) * P.nex + u32(ex);
      let ce = sh[curOff + c];
      var xNew = ce;
#if MASK == 0
      if (ok) {
#else
      if (ok && !inPad(u32(ex), u32(ey), u32(ez))) {
#endif
        var lap = 0.0; var nb = 0.0;
        if (ex > 0) { lap += ce - sh[curOff + c - 1u]; nb += 1.0; }
        if (ex + 1 < i32(P.nex)) { lap += ce - sh[curOff + c + 1u]; nb += 1.0; }
        if (ey > 0) { lap += ce - sh[curOff + c - 18u]; nb += 1.0; }
        if (ey + 1 < i32(P.ney)) { lap += ce - sh[curOff + c + 18u]; nb += 1.0; }
        if (ez > 0) { lap += ce - sh[prevOff + c]; nb += 1.0; }
        if (ez + 1 < i32(P.nez)) { lap += ce - sh[nxtOff + c]; nb += 1.0; }
        let a = loadAE(u32(ex), u32(ey), u32(ez), sxy);
        let e = Ei(ce); let de = dEi(ce); let d2e = d2Ei(ce);
        let gr = -a * de / (e * e) + 2.0 * P.nun * ce + gWell * dpsi(ce) + gq * lap;
        let fc = a * (2.0 * de * de / (e * e * e) - d2e / (e * e));
        let dw = max(2.0 - 12.0 * ce * (1.0 - ce), 2.0);
        let h = max(fc, 0.0) + 2.0 * P.nun + gWell * dw + 2.0 * gq * nb + 1e-30;
        let st = clamp(-gr / h, -P.mv, P.mv);
        var best = 0.0; var bv = 0.0;
        var s = st;
        for (var k = 0; k < 4; k++) {
          let x = ce + s; let d = s;
          let exv = Ei(x);
          let dComp = a * (e - exv) / (e * exv);
          let dPsi = d * (1.0 - x - ce) * (x * (1.0 - x) + ce * (1.0 - ce));
          let v = dComp + gWell * dPsi + (2.0 * P.nun * ce + gq * lap) * d + (P.nun + gq * nb) * d * d;
          if (v < bv) { bv = v; best = d; }
          s *= 0.5;
        }
        xNew = ce + best;
      }
      PHIOUT[eIdx] = xNew;
      let eNew = Ei(xNew);
      eOut = eNew;
      if ((ez & 1) == 0) { eEven = eNew; }
      else { E[(u32(ez) >> 1u) * sxy + u32(ey) * P.nex + u32(ex)] = pack2f16(eEven, eNew, ${E_SCALE}); }
    }
    shPool[lidx] = eOut;
    workgroupBarrier();
    if ((lx & 1u) == 0u && (ly & 1u) == 0u && validXY) {
      let s4 = shPool[lidx] + shPool[lidx + 1u] + shPool[lidx + 16u] + shPool[lidx + 17u];
      if ((ez & 1) == 0) {
        poolEven = s4;
      } else {
        let ec = 0.25 * (poolEven + s4);
        let cx = u32(ex) >> 1u;
        let cy = u32(ey) >> 1u;
        let cz = u32(ez) >> 1u;
        if ((cz & 1u) == 0u) {
          e1Even = ec;
        } else {
          E1[(cz >> 1u) * sxyC + cy * nxc + cx] = pack2f16(e1Even, ec, ${E_SCALE_COARSE});
        }
      }
    }
    workgroupBarrier();
    let tmp = prevSlot; prevSlot = curSlot; curSlot = nxtSlot; nxtSlot = tmp;
  }
}
