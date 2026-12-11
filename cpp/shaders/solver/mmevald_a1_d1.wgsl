// Solver kernel 'mmevald_a1_d1'. The $-braced names are parameters that cpp/src/solver.cpp fills in.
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
@group(0) @binding(5) var<storage, read_write> PART: array<vec4f>;

fn Ei(x: f32) -> f32 { let t = max(x, 0.0); return P.emin + (t * t) * (P.e0 - P.emin); }
fn dEi(x: f32) -> f32 { let t = max(x, 0.0); return 2.0 * t * (P.e0 - P.emin); }
fn d2Ei(x: f32) -> f32 { return select(0.0, 2.0 * (P.e0 - P.emin), x > 0.0); }
fn psi(x: f32) -> f32 { return x * x * (1.0 - x) * (1.0 - x); }
fn dpsi(x: f32) -> f32 { return 2.0 * x * (1.0 - x) * (1.0 - 2.0 * x); }


const AE_INV_SC: f32 = ${AE_INV_SCALE};
fn loadAE(ex: u32, ey: u32, ez: u32, sxy: u32) -> f32 {
  let pair = unpack2x16float(AE[(ez >> 1u) * sxy + ey * P.nex + ex]);
  let sa = select(pair.x, pair.y, (ez & 1u) != 0u) * AE_INV_SC;
  return sa * sa;
}


var<workgroup> shP: array<f32, 578>;
var<workgroup> shD: array<f32, 578>;
var<workgroup> shRed: array<vec4f, 256>;

fn loadD(tx: u32, ty: u32, ez: u32, sxy: u32) -> f32 {

  let dp = unpack2x16float(D[(ez >> 1u) * sxy + ty * P.nex + tx]);
  return select(dp.x, dp.y, (ez & 1u) != 0u) * ${D_INV_SCALE};

}

fn cand4(p: f32, d: f32, s: vec4f) -> vec4f {
  return vec4f(p) + clamp(s * d, vec4f(-P.mv), vec4f(P.mv));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
  let bx = wid.x * 16u; let by = wid.y * 16u;
  let bz0 = wid.z * ${BZ_DESIGN_U}; let bz1 = min(bz0 + ${BZ_DESIGN_U}, P.nez);
  let ex = bx + lx; let ey = by + ly;
  let validXY = (ex < P.nex && ey < P.ney);
  let sxy = P.nex * P.ney;
  let s = vec4f(P.s0, P.s1, P.s2, P.s3) * S[126u];
  let gqHalf = 0.5 * P.gamn * P.eps;
  let gWell = P.gamn / P.eps;

  for (var t = lidx; t < 289u; t += 256u) {
    let tx = bx + (t % 17u); let ty = by + (t / 17u);
    if (tx < P.nex && ty < P.ney && bz0 < P.nez) {
      shP[t] = PHI[bz0 * sxy + ty * P.nex + tx];
      shD[t] = loadD(tx, ty, bz0, sxy);
    } else {
      shP[t] = 0.0; shD[t] = 0.0;
    }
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
      if (tx < P.nex && ty < P.ney && ezN < P.nez) {
        shP[nxtOff + t] = PHI[ezN * sxy + ty * P.nex + tx];
        shD[nxtOff + t] = loadD(tx, ty, ezN, sxy);
      } else {
        shP[nxtOff + t] = 0.0; shD[nxtOff + t] = 0.0;
      }
    }
    workgroupBarrier();

    if (validXY) {
      let cIdx = curOff + ly * 17u + lx;
      let p = shP[cIdx];
      let d = shD[cIdx];
      var cv = vec4f(p);
      var dc = vec4f(0.0);
      if (d != 0.0) {
        cv = cand4(p, d, s);
        dc = cv - vec4f(p);
        let a = loadAE(ex, ey, ez, sxy);
        let ep = Ei(p);
        let ec = vec4f(Ei(cv.x), Ei(cv.y), Ei(cv.z), Ei(cv.w));
        let dComp = a * (vec4f(ep) - ec) / (vec4f(ep) * ec);
        let up = p * (1.0 - p);
        let uc = cv * (vec4f(1.0) - cv);
        let dPsi = (dc * (vec4f(1.0) - cv - vec4f(p))) * (uc + vec4f(up));
        acc += dComp + P.nun * dc * (cv + vec4f(p)) + gWell * dPsi;
      }
      var dEdge = vec4f(0.0);
      if (ex + 1u < P.nex) {
        let dx = shD[cIdx + 1u];
        if (d != 0.0 || dx != 0.0) {
          let px = shP[cIdx + 1u];
          let cx = cand4(px, dx, s);
          dEdge += (dc - (cx - vec4f(px))) * ((cv - cx) + vec4f(p - px));
        }
      }
      if (ey + 1u < P.ney) {
        let dy = shD[cIdx + 17u];
        if (d != 0.0 || dy != 0.0) {
          let py = shP[cIdx + 17u];
          let cy = cand4(py, dy, s);
          dEdge += (dc - (cy - vec4f(py))) * ((cv - cy) + vec4f(p - py));
        }
      }
      if (ezN < P.nez) {
        let dz = shD[nxtOff + ly * 17u + lx];
        if (d != 0.0 || dz != 0.0) {
          let pz = shP[nxtOff + ly * 17u + lx];
          let cz = cand4(pz, dz, s);
          dEdge += (dc - (cz - vec4f(pz))) * ((cv - cz) + vec4f(p - pz));
        }
      }
      acc += gqHalf * dEdge;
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
