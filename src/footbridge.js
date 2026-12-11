// Centripetal Catmull-Rom 3D spline and footbridge scene geometry helpers.
// Self-contained (no WebGPU dependencies) so demo/main3d.js, recorders, and future C++ ports can share the exact math.

export const PRIM_KIND = {
  BOX: 1,
  RIBBON: 2,
  CAPSULE: 3,
  SPHERE: 4,
};

export const PRIM_ROLE = {
  FREE: 0,
  SOLID: 1,
  VOID: 2,
};

// Evaluate centripetal Catmull-Rom spline (alpha = 0.5) through pts = [[x,y,z], ...] at u in [0, 1].
export function evalCatmullRom(pts, u) {
  const n = pts.length;
  if (n === 0) return [0, 0, 0];
  if (n === 1) return [...pts[0]];
  const uc = Math.max(0, Math.min(1, u));
  const segs = n - 1;
  const scaled = uc * segs;
  const i = Math.min(segs - 1, Math.floor(scaled));
  const s = scaled - i;

  const p1 = pts[i];
  const p2 = pts[i + 1];
  const p0 = i > 0 ? pts[i - 1] : [2 * p1[0] - p2[0], 2 * p1[1] - p2[1], 2 * p1[2] - p2[2]];
  const p3 = i + 2 < n ? pts[i + 2] : [2 * p2[0] - p1[0], 2 * p2[1] - p1[1], 2 * p2[2] - p1[2]];

  const dist = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  const t0 = 0;
  const t1 = t0 + Math.sqrt(Math.max(dist(p0, p1), 1e-6));
  const t2 = t1 + Math.sqrt(Math.max(dist(p1, p2), 1e-6));
  const t3 = t2 + Math.sqrt(Math.max(dist(p2, p3), 1e-6));
  const t = t1 + s * (t2 - t1);

  const lerp3 = (a, b, ta, tb) => {
    const w = (t - ta) / Math.max(tb - ta, 1e-9);
    const mw = 1 - w;
    return [mw * a[0] + w * b[0], mw * a[1] + w * b[1], mw * a[2] + w * b[2]];
  };

  const A1 = lerp3(p0, p1, t0, t1);
  const A2 = lerp3(p1, p2, t1, t2);
  const A3 = lerp3(p2, p3, t2, t3);
  const B1 = lerp3(A1, A2, t0, t2);
  const B2 = lerp3(A2, A3, t1, t3);
  return lerp3(B1, B2, t1, t2);
}

// Sample the spline into `segments + 1` points in domain coordinates [0, Lx] x [0, 1] x [0, Lz].
export function sampleSpline(pts, segments = 32) {
  const out = [];
  for (let k = 0; k <= segments; k++) {
    out.push(evalCatmullRom(pts, k / segments));
  }
  return out;
}

// Sample a distributed-load glyph along the spline centerline with even world-space arc-length spacing.
// Arrows point straight down (-y) toward the walkway; `withRail` also joins their tails by a smooth top rail (off).
// Arrow length scales gently as refLength / length (proportional to load per unit length for constant totalF).
export function sampleDistributedLoad(points, {
  spacing = 0.13,
  arrowLen = 0.125,
  yGap = 0.015,
  endMargin = 0.02,
  refLength = 1.96,
  proportional = true,
  substeps = 128,
  withRail = false,
} = {}) {
  const dense = sampleSpline(points, substeps);
  const cum = new Float64Array(dense.length);
  for (let i = 1; i < dense.length; i++) {
    const a = dense[i - 1], b = dense[i];
    cum[i] = cum[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const L = cum[dense.length - 1];
  if (L < 1e-6) return { length: 0, arrowLen, arrows: [], rail: [], outerRails: [] };

  const evalAtS = s => {
    const sc = Math.max(0, Math.min(L, s));
    let lo = 0, hi = dense.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (cum[mid] <= sc) lo = mid; else hi = mid;
    }
    const seg = Math.max(cum[hi] - cum[lo], 1e-9);
    const t = (sc - cum[lo]) / seg;
    const a = dense[lo], b = dense[hi];
    return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  };

  const len = proportional ? arrowLen * Math.max(0.65, Math.min(1.25, refLength / L)) : arrowLen;
  const halfSpan = Math.max(0, 0.5 * L - endMargin);
  const kMax = Math.floor(halfSpan / spacing + 1e-6);
  const rem = halfSpan - kMax * spacing;
  const fadeBand = 0.18 * spacing;
  const outerAlpha = (kMax > 0 && rem < fadeBand) ? Math.max(0, Math.min(1, rem / fadeBand)) : 1.0;

  const sampleRailSeg = (sa, sb) => {
    const steps = Math.max(4, Math.ceil(Math.abs(sb - sa) / 0.04));
    const pts = [];
    for (let i = 0; i <= steps; i++) {
      const p = evalAtS(sa + (sb - sa) * (i / steps));
      pts.push([p[0], p[1] + yGap + len, p[2]]);
    }
    return pts;
  };

  const arrows = [];
  for (let k = -kMax; k <= kMax; k++) {
    const a = Math.abs(k) === kMax ? outerAlpha : 1.0;
    if (a <= 0.02) continue;
    const p = evalAtS(0.5 * L + k * spacing);
    arrows.push({
      tip: [p[0], p[1] + yGap, p[2]],
      tail: [p[0], p[1] + yGap + len, p[2]],
      alpha: a,
    });
  }

  // Main rail connects all full-opacity arrows; if the outermost pair is fading in during a drag,
  // its two outer connecting rail bays carry the exact same alpha so every arrow tail always joins the rail cleanly.
  const kSolid = (kMax > 0 && outerAlpha < 0.999) ? kMax - 1 : kMax;
  const rail = withRail && kSolid >= 0
    ? sampleRailSeg(0.5 * L - kSolid * spacing, 0.5 * L + kSolid * spacing)
    : [];
  const outerRails = [];
  if (withRail && kMax > kSolid && outerAlpha > 0.02) {
    outerRails.push({ pts: sampleRailSeg(0.5 * L - kMax * spacing, 0.5 * L - kSolid * spacing), alpha: outerAlpha });
    outerRails.push({ pts: sampleRailSeg(0.5 * L + kSolid * spacing, 0.5 * L + kMax * spacing), alpha: outerAlpha });
  }
  return { length: L, arrowLen: len, arrows, rail, outerRails };
}

// Build GPU primitive list for the footbridge: optional clearance box (VOID) followed by deck ribbon segments (SOLID + loaded).
// List order gives deck segments precedence over the clearance box so loaded deck nodes always stay solid.
export function buildFootbridgePrimitives({
  points,
  deckWidth = 0.16,
  deckThickness = 3 / 256,
  headroom = 0,
  headroomWidthFrac = 1.0,
  segments = 32,
  clearBox = null,
} = {}) {
  const prims = [];
  if (clearBox && clearBox.enabled !== false) {
    const min = clearBox.min || [
      clearBox.cx - clearBox.sx / 2,
      clearBox.cy - clearBox.sy / 2,
      clearBox.cz - clearBox.sz / 2,
    ];
    const max = clearBox.max || [
      clearBox.cx + clearBox.sx / 2,
      clearBox.cy + clearBox.sy / 2,
      clearBox.cz + clearBox.sz / 2,
    ];
    prims.push({
      kind: PRIM_KIND.BOX,
      role: PRIM_ROLE.VOID,
      a: min,
      b: max,
      r: 0,
      t: 0,
      flags: 0,
    });
  }
  const samples = sampleSpline(points, segments);
  const hw = deckWidth / 2;
  for (let k = 0; k < samples.length - 1; k++) {
    prims.push({
      kind: PRIM_KIND.RIBBON,
      role: PRIM_ROLE.SOLID,
      a: samples[k],
      b: samples[k + 1],
      r: hw,
      t: deckThickness,
      headroom,
      headroomWidthFrac,
      flags: 1, // bit 0: apply distributed vertical load on top surface
    });
  }
  return { prims, samples };
}

// Default footbridge configuration in domain coordinates (domain Lx x 1 x Lz = 2 x 1 x 1).
// Supports: four small point-like corner footings (0.10 x 0.10 in domain units, aligned to the 4x2x2 coarsest
// multigrid corners) supporting a wide, razor-thin 1-cell walkway at y = 0.94 so four leaning trunks fork 2-3
// generations into fine branching canopies (matching the tree-like structure of the deck reference).
export function defaultFootbridgeConfig(Lx = 2, Lz = 1) {
  return {
    supports: [
      { rect: [0, 0, 0, 0.05, 0, 0.10] },
      { rect: [0, 0, 0.90, 0.05, 0, 1] },
      { rect: [0.95, 0, 0, 1, 0, 0.10] },
      { rect: [0.95, 0, 0.90, 1, 0, 1] },
    ],
    points: [
      [0.02, 0.94, 0.5 * Lz],
      [0.50, 0.94, 0.5 * Lz],
      [1.00, 0.94, 0.5 * Lz],
      [1.50, 0.94, 0.5 * Lz],
      [Lx - 0.02, 0.94, 0.5 * Lz],
    ],
    deckWidth: 0.46,
    deckThickCells: 1,
    headroom: 0.06,
    headroomWidthFrac: 1.05,
    segments: 32,
    totalF: 1.0,
    // Wide highway/ship clearance envelope parked cleanly in front of the bridge (+z side, outside z in [0, 1]),
    // ready to be pushed under the center where it forces all four leaning tree canopies to part wide around it.
    clearBox: {
      enabled: true,
      cx: 0.5 * Lx,
      cy: 0.39,
      cz: Lz + 0.44,
      sx: 0.96,
      sy: 0.78,
      sz: 0.76,
    },
    // Exact SCENES.deck weights: r512 = 36 * 0.95 * (sqrt(2)/6) / (2 * 256 * 0.14) = 0.1125 < 0.125
    volPenalty: 36,
    gamma: 0.14,
    loadGlyph: {
      spacing: 0.13,
      arrowLen: 0.125,
      yGap: 0.015,
      endMargin: 0.02,
      refLength: Lx - 0.04,
      proportional: true,
    },
    cam: { az: 0.56, el: 0.27, dist: 4.08, fov: 32, target: [0.5 * Lx, 0.42, 0.58 * Lz] },
  };
}
