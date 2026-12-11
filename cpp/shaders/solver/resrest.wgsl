// Solver kernel family 'resrest'. Flags: F16_X, F16_B, F16_BC, SPARSE (dispatched over the active tiles), LSKIP.
// LSKIP (from level 1 of the sparse state step, whose mask holds every node outside the active set): a tile of coarse
// nodes whose fine nodes are all held gets zeros, and once BC holds them (LFLAGS = 0, see tilemark.wgsl) its
// workgroup does nothing. (P.p1, P.p2: tiles along x and y.)
// The $-braced names are numeric parameters; cpp/src/solver.cpp sets both.
struct RestrictU {
  nexF: u32, neyF: u32, nezF: u32, nnxF: u32,
  nnyF: u32, nnzF: u32, strideF: u32, nPlaneF: u32,
  nnxC: u32, nnyC: u32, nnzC: u32, strideC: u32,
  nPlaneC: u32, omega0: f32, p1: u32, p2: u32,
};
@group(0) @binding(0) var<uniform> P: RestrictU;
#if !F16_X
@group(0) @binding(1) var<storage, read> X: array<f32>;
#else
@group(0) @binding(1) var<storage, read> X: array<u32>;
#endif
#if !F16_B
@group(0) @binding(2) var<storage, read> B: array<f32>;
#else
@group(0) @binding(2) var<storage, read> B: array<u32>;
#endif
@group(0) @binding(3) var<storage, read> E: array<u32>;
@group(0) @binding(4) var<storage, read> MASKF: array<u32>;
@group(0) @binding(5) var<storage, read> MASKC: array<u32>;
#if LSKIP
@group(0) @binding(8) var<storage, read> LFLAGS: array<u32>;
#endif
#if !F16_BC
@group(0) @binding(6) var<storage, read_write> BC: array<f32>;
#else
@group(0) @binding(6) var<storage, read_write> BC: array<u32>;
#endif
#if F16_X
@group(0) @binding(7) var<storage, read> S: array<f32>;
#endif
#if SPARSE
@group(0) @binding(11) var TILES: texture_2d<u32>;
#endif
#include "solver/inc/f16.wgsl"
#include "solver/inc/elasticity.wgsl"
#include "solver/inc/element.wgsl"
#if !F16_X
fn loadXRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
#else

fn loadXRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnxF) || iy < 0 || iy >= i32(P.nnyF) || iz < 0 || iz >= i32(P.nnzF)) { return vec3f(0.0); }
#if !F16_X
  let idx = (u32(iz) * P.nnyF + u32(iy)) * P.strideF + u32(ix);
  return vec3f(X[idx], X[idx + P.nPlaneF], X[idx + 2u * P.nPlaneF]);
#else
  let pidx = ((u32(iz) >> 1u) * P.nnyF + u32(iy)) * P.strideF + u32(ix);
  let px = unpack2x16float(X[pidx]);
  let py = unpack2x16float(X[pidx + nPlaneP]);
  let pz = unpack2x16float(X[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
#endif
}
#if !F16_B
fn loadBRaw(ix: i32, iy: i32, iz: i32) -> vec3f {
#else

fn loadBRaw(ix: i32, iy: i32, iz: i32, nPlaneP: u32, invSc: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnxF) || iy < 0 || iy >= i32(P.nnyF) || iz < 0 || iz >= i32(P.nnzF)) { return vec3f(0.0); }
#if !F16_B
  let idx = (u32(iz) * P.nnyF + u32(iy)) * P.strideF + u32(ix);
  return vec3f(B[idx], B[idx + P.nPlaneF], B[idx + 2u * P.nPlaneF]);
#else
  let pidx = ((u32(iz) >> 1u) * P.nnyF + u32(iy)) * P.strideF + u32(ix);
  let px = unpack2x16float(B[pidx]);
  let py = unpack2x16float(B[pidx + nPlaneP]);
  let pz = unpack2x16float(B[pidx + 2u * nPlaneP]);
  let odd = (iz & 1) != 0;
  return vec3f(select(px.x, px.y, odd), select(py.x, py.y, odd), select(pz.x, pz.y, odd)) * invSc;
#endif
}
var<workgroup> suX: array<f32, 578>;
var<workgroup> suY: array<f32, 578>;
var<workgroup> suZ: array<f32, 578>;
var<workgroup> sh1x: array<f32, 256>;
var<workgroup> sh1y: array<f32, 256>;
var<workgroup> sh1z: array<f32, 256>;
var<workgroup> sh2x: array<f32, 256>;
var<workgroup> sh2y: array<f32, 256>;
var<workgroup> sh2z: array<f32, 256>;
var<workgroup> sh3x: array<f32, 256>;
var<workgroup> sh3y: array<f32, 256>;
var<workgroup> sh3z: array<f32, 256>;
#if !F16_X
fn loadNode(ix: i32, iy: i32, iz: i32) -> vec3f {
#else

fn loadNode(ix: i32, iy: i32, iz: i32, nPlaneFP: u32, invScX: f32) -> vec3f {
#endif
  if (ix < 0 || ix >= i32(P.nnxF) || iy < 0 || iy >= i32(P.nnyF) || iz < 0 || iz >= i32(P.nnzF)) { return vec3f(0.0); }
  let m = nodeMask(&MASKF, u32(ix), u32(iy), u32(iz), P.nnxF, P.nnyF);
#if !F16_X
  return loadXRaw(ix, iy, iz) * m;
#else
  return loadXRaw(ix, iy, iz, nPlaneFP, invScX) * m;
#endif
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wid: vec3u, @builtin(local_invocation_id) lid: vec3u) {
  let lx = lid.x; let ly = lid.y; let lidx = ly * 16u + lx;
#include "solver/inc/tile.wgsl"
#if LSKIP
  if (LFLAGS[(tw.z * P.p2 + tw.y) * P.p1 + tw.x] == 0u) { return; }
#endif
  let cx0 = i32(tw.x * 7u);
  let cy0 = i32(tw.y * 7u);
#if !F16_B || F16_BC
  let cz0 = i32(tw.z * ${BZC_U});
  let cz1 = min(cz0 + ${BZC}, i32(P.nnzC));
#else
  let cz0 = i32(tw.z * 4u);
  let cz1 = min(cz0 + 4, i32(P.nnzC));
#endif
  let bx = 2 * cx0 - 1;
  let by = 2 * cy0 - 1;
  let ex = bx - 1 + i32(lx);
  let ey = by - 1 + i32(ly);
  let validXY = (ex >= 0 && ex < i32(P.nexF) && ey >= 0 && ey < i32(P.neyF));
  let eXY = u32(max(ey, 0)) * P.nexF + u32(max(ex, 0));
  let eSlice = P.nexF * P.neyF;
  let zStart = 2 * cz0 - 2;
  let zEnd = 2 * cz1 - 1;
#if F16_X
  let nPlaneFP = P.strideF * P.nnyF * ((P.nnzF + 1u) >> 1u);
#endif
#if F16_BC
  let nPlaneCP = P.strideC * P.nnyC * ((P.nnzC + 1u) >> 1u);
#endif
#if F16_X
  let invScX = 1.0 / max(S[169u], 1e-30);
#endif
#if !F16_B && F16_BC
  let scBC = S[168u] * 0.500000000;
#endif
#if F16_B
  let invScB = 1.0 / max(S[168u] * ${B_SCALE_MUL}, 1e-30);
#endif
#if F16_B && F16_BC
  let scBC = S[168u] * ${B_SCALE_MUL_COARSE};
#endif
  let tx0 = i32(lidx % 17u); let ty0 = i32(lidx / 17u);
  let t1 = lidx + 256u; let hasT1 = t1 < 289u;
  let tx1 = i32(t1 % 17u); let ty1 = i32(t1 / 17u);
  {
#if !F16_X
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zStart);
#else
    let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zStart, nPlaneFP, invScX);
#endif
    suX[lidx] = v0.x; suY[lidx] = v0.y; suZ[lidx] = v0.z;
    if (hasT1) {
#if !F16_X
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zStart);
#else
      let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zStart, nPlaneFP, invScX);
#endif
      suX[t1] = v1.x; suY[t1] = v1.y; suZ[t1] = v1.z;
    }
  }
  workgroupBarrier();
  var pf4 = vec3f(0.0); var pf5 = vec3f(0.0); var pf6 = vec3f(0.0); var pf7 = vec3f(0.0);
  var curSlot = 0u;
  var accCur = vec3f(0.0);
#if F16_BC
  var bcEven = vec3f(0.0);
#endif
  let ci = lidx % 7u;
  let cj = lidx / 7u;
  for (var ez = zStart; ez <= zEnd; ez++) {
    let nxtSlot = 1u - curSlot;
    let curOff = curSlot * 289u;
    let nxtOff = nxtSlot * 289u;
    let zLoad = ez + 1;
    {
#if !F16_X
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad);
#else
      let v0 = loadNode(bx - 1 + tx0, by - 1 + ty0, zLoad, nPlaneFP, invScX);
#endif
      suX[nxtOff + lidx] = v0.x; suY[nxtOff + lidx] = v0.y; suZ[nxtOff + lidx] = v0.z;
      if (hasT1) {
#if !F16_X
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad);
#else
        let v1 = loadNode(bx - 1 + tx1, by - 1 + ty1, zLoad, nPlaneFP, invScX);
#endif
        suX[nxtOff + t1] = v1.x; suY[nxtOff + t1] = v1.y; suZ[nxtOff + t1] = v1.z;
      }
    }
    workgroupBarrier();
    var f0 = vec3f(0.0); var f1 = vec3f(0.0); var f2 = vec3f(0.0); var f3 = vec3f(0.0);
    var nf4 = vec3f(0.0); var nf5 = vec3f(0.0); var nf6 = vec3f(0.0); var nf7 = vec3f(0.0);
    if (validXY && ez >= 0 && ez < i32(P.nezF)) {
      let i00 = ly * 17u + lx; let i10 = i00 + 1u; let i01 = i00 + 17u; let i11 = i01 + 1u;
      let ep = unpack2x16float(E[(u32(ez) >> 1u) * eSlice + eXY]);
      let Ee = select(ep.x, ep.y, (ez & 1) != 0) * ${E_INV_SCALE};
      let F = hadamardApply(
        vec3f(suX[curOff+i00], suY[curOff+i00], suZ[curOff+i00]),
        vec3f(suX[curOff+i10], suY[curOff+i10], suZ[curOff+i10]),
        vec3f(suX[curOff+i01], suY[curOff+i01], suZ[curOff+i01]),
        vec3f(suX[curOff+i11], suY[curOff+i11], suZ[curOff+i11]),
        vec3f(suX[nxtOff+i00], suY[nxtOff+i00], suZ[nxtOff+i00]),
        vec3f(suX[nxtOff+i10], suY[nxtOff+i10], suZ[nxtOff+i10]),
        vec3f(suX[nxtOff+i01], suY[nxtOff+i01], suZ[nxtOff+i01]),
        vec3f(suX[nxtOff+i11], suY[nxtOff+i11], suZ[nxtOff+i11]), Ee);
      f0 = F.f0; f1 = F.f1; f2 = F.f2; f3 = F.f3;
      nf4 = F.f4; nf5 = F.f5; nf6 = F.f6; nf7 = F.f7;
    }
    if (ez >= 2 * cz0 - 1) {
      let p0 = f0 + pf4; let p1 = f1 + pf5; let p2 = f2 + pf6; let p3 = f3 + pf7;
      sh1x[lidx] = p1.x; sh1y[lidx] = p1.y; sh1z[lidx] = p1.z;
      sh2x[lidx] = p3.x; sh2y[lidx] = p3.y; sh2z[lidx] = p3.z;
      workgroupBarrier();
      var rowBot = p0; var rowTop = p2;
      if (lx >= 1u) {
        let lm = lidx - 1u;
        rowBot += vec3f(sh1x[lm], sh1y[lm], sh1z[lm]);
        rowTop += vec3f(sh2x[lm], sh2y[lm], sh2z[lm]);
      }
      sh3x[lidx] = rowTop.x; sh3y[lidx] = rowTop.y; sh3z[lidx] = rowTop.z;
      workgroupBarrier();
      var rf = vec3f(0.0);
      if (lx >= 1u && ly >= 1u) {
        let ox = bx + i32(lx - 1u);
        let oy = by + i32(ly - 1u);
        if (ox >= 0 && ox < i32(P.nnxF) && oy >= 0 && oy < i32(P.nnyF) && ez >= 0 && ez < i32(P.nnzF)) {
          let ym = lidx - 16u;
          let a = rowBot + vec3f(sh3x[ym], sh3y[ym], sh3z[ym]);
          let m = nodeMask(&MASKF, u32(ox), u32(oy), u32(ez), P.nnxF, P.nnyF);
#if !F16_B
          rf = (loadBRaw(ox, oy, ez) - a) * m;
#else
          rf = (loadBRaw(ox, oy, ez, nPlaneFP, invScB) - a) * m;
#endif
        }
      }
      // Write rf into sh2 (free since Barrier 3!) -> eliminates Barrier 5!
      sh2x[lidx] = rf.x; sh2y[lidx] = rf.y; sh2z[lidx] = rf.z;
      workgroupBarrier();
      if (lidx < 49u) {
        let lxc = 2u * ci + 2u;
        let lyc = 2u * cj + 2u;
        let cidx = lyc * 16u + lxc;
        let sC = vec3f(sh2x[cidx], sh2y[cidx], sh2z[cidx]);
        let sE = vec3f(sh2x[cidx - 1u] + sh2x[cidx + 1u] + sh2x[cidx - 16u] + sh2x[cidx + 16u],
                       sh2y[cidx - 1u] + sh2y[cidx + 1u] + sh2y[cidx - 16u] + sh2y[cidx + 16u],
                       sh2z[cidx - 1u] + sh2z[cidx + 1u] + sh2z[cidx - 16u] + sh2z[cidx + 16u]);
        let sK = vec3f(sh2x[cidx - 17u] + sh2x[cidx - 15u] + sh2x[cidx + 15u] + sh2x[cidx + 17u],
                       sh2y[cidx - 17u] + sh2y[cidx - 15u] + sh2y[cidx + 15u] + sh2y[cidx + 17u],
                       sh2z[cidx - 17u] + sh2z[cidx - 15u] + sh2z[cidx + 15u] + sh2z[cidx + 17u]);
        let xySum = sC + 0.5 * sE + 0.25 * sK;
        let relZ = u32(ez - (2 * cz0 - 1));
        if ((relZ & 1u) == 0u) {
          let half = 0.5 * xySum;
          if (relZ > 0u) {
            let ck = u32(cz0) + (relZ >> 1u) - 1u;
            let cx = u32(cx0) + ci;
            let cy = u32(cy0) + cj;
            if (cx < P.nnxC && cy < P.nnyC && ck < P.nnzC) {
              let mc = nodeMask(&MASKC, cx, cy, ck, P.nnxC, P.nnyC);
              let val = (accCur + half) * mc;
#if !F16_BC
              let outC = (ck * P.nnyC + cy) * P.strideC + cx;
              BC[outC] = val.x;
              BC[outC + P.nPlaneC] = val.y;
              BC[outC + 2u * P.nPlaneC] = val.z;
#else
              if ((ck & 1u) == 0u) {
                bcEven = val;
                if (ck + 1u == P.nnzC) {
                  let pidxC = ((ck >> 1u) * P.nnyC + cy) * P.strideC + cx;
                  BC[pidxC] = pack2f16(val.x, 0.0, scBC);
                  BC[pidxC + nPlaneCP] = pack2f16(val.y, 0.0, scBC);
                  BC[pidxC + 2u * nPlaneCP] = pack2f16(val.z, 0.0, scBC);
                }
              } else {
                let pidxC = ((ck >> 1u) * P.nnyC + cy) * P.strideC + cx;
                BC[pidxC] = pack2f16(bcEven.x, val.x, scBC);
                BC[pidxC + nPlaneCP] = pack2f16(bcEven.y, val.y, scBC);
                BC[pidxC + 2u * nPlaneCP] = pack2f16(bcEven.z, val.z, scBC);
              }
#endif
            }
          }
          accCur = half;
        } else {
          accCur += xySum;
        }
      }
    } else {
      workgroupBarrier();
    }
    pf4 = nf4; pf5 = nf5; pf6 = nf6; pf7 = nf7;
    curSlot = nxtSlot;
  }
}
