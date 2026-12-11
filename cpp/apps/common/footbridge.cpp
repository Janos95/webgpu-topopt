#include "common/footbridge.h"

#include <algorithm>
#include <cmath>

namespace app {
namespace {
// Math.hypot of V8 (scaled Kahan sum): the glyph's arc lengths decide how many arrows are drawn
double hypot3(double x, double y, double z) {
  const double m = std::max(std::fabs(x), std::max(std::fabs(y), std::fabs(z)));
  if (m == 0) return 0;
  double sum = 0, comp = 0;
  for (double v : {x, y, z}) {
    const double n = std::fabs(v) / m, summand = n * n - comp, prelim = sum + summand;
    comp = (prelim - sum) - summand;
    sum = prelim;
  }
  return std::sqrt(sum) * m;
}
}  // namespace

FootbridgeConfig defaultFootbridgeConfig(double Lx, double Lz) {
  FootbridgeConfig c;
  // four small corner footings, aligned to the corners of the coarsest multigrid level
  for (const std::array<double, 6>& r : {std::array<double, 6>{0, 0, 0, 0.05, 0, 0.10}, {0, 0, 0.90, 0.05, 0, 1}, {0.95, 0, 0, 1, 0, 0.10}, {0.95, 0, 0.90, 1, 0, 1}})
    c.supports.push_back({r});
  c.points = {{0.02, 0.94, 0.5 * Lz}, {0.50, 0.94, 0.5 * Lz}, {1.00, 0.94, 0.5 * Lz}, {1.50, 0.94, 0.5 * Lz}, {Lx - 0.02, 0.94, 0.5 * Lz}};
  // a wide clearance envelope parked in front of the bridge, ready to be pushed under it
  c.clearBox = {true, 0.5 * Lx, 0.39, Lz + 0.44, 0.96, 0.78, 0.76};
  c.loadGlyph.refLength = Lx - 0.04;
  c.cam.az = 0.56; c.cam.el = 0.27; c.cam.dist = 4.08; c.cam.fov = 32;
  c.cam.target = Vec3{0.5 * Lx, 0.42, 0.58 * Lz};
  return c;
}

FootbridgePrimitives buildFootbridgePrimitives(const FootbridgeConfig& cfg, uint32_t ny) {
  FootbridgePrimitives out;
  if (cfg.clearBox.enabled) {
    topopt::Primitive box;
    box.kind = topopt::Primitive::Kind::Box;
    box.role = topopt::Primitive::Role::Void;
    box.a = cfg.clearBox.lo();
    box.b = cfg.clearBox.hi();
    out.prims.push_back(box);
  }
  out.samples = topopt::sampleSpline(cfg.points, cfg.segments);
  topopt::RibbonOptions ro;
  ro.width = cfg.deckWidth;
  ro.thickness = double(cfg.deckThickCells) / ny;
  ro.headroom = cfg.headroom;
  ro.headroomWidthFrac = cfg.headroomWidthFrac;
  for (const topopt::Primitive& p : topopt::ribbonPrimitives(out.samples, ro)) out.prims.push_back(p);
  return out;
}

LoadGlyph sampleDistributedLoad(const std::vector<Vec3>& points, const LoadGlyphOptions& o) {
  LoadGlyph g;
  g.arrowLen = o.arrowLen;
  const std::vector<Vec3> dense = topopt::sampleSpline(points, o.substeps);
  std::vector<double> cum(dense.size(), 0.0);
  for (size_t i = 1; i < dense.size(); i++) {
    const Vec3 &a = dense[i - 1], &b = dense[i];
    cum[i] = cum[i - 1] + hypot3(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
  }
  const double L = cum.back();
  if (L < 1e-6) return g;
  auto evalAtS = [&](double s) {
    const double sc = std::max(0.0, std::min(L, s));
    size_t lo = 0, hi = dense.size() - 1;
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) >> 1;
      if (cum[mid] <= sc) lo = mid; else hi = mid;
    }
    const double seg = std::max(cum[hi] - cum[lo], 1e-9);
    const double t = (sc - cum[lo]) / seg;
    const Vec3 &a = dense[lo], &b = dense[hi];
    return Vec3{a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
  };
  // the arrow length follows the load per unit length (the total force is fixed)
  const double len = o.proportional ? o.arrowLen * std::max(0.65, std::min(1.25, o.refLength / L)) : o.arrowLen;
  const double halfSpan = std::max(0.0, 0.5 * L - o.endMargin);
  const int kMax = int(std::floor(halfSpan / o.spacing + 1e-6));
  const double rem = halfSpan - kMax * o.spacing;
  const double fadeBand = 0.18 * o.spacing;
  const double outerAlpha = (kMax > 0 && rem < fadeBand) ? std::max(0.0, std::min(1.0, rem / fadeBand)) : 1.0;
  for (int k = -kMax; k <= kMax; k++) {
    const double a = std::abs(k) == kMax ? outerAlpha : 1.0;
    if (a <= 0.02) continue;
    const Vec3 p = evalAtS(0.5 * L + k * o.spacing);
    g.arrows.push_back({{p[0], p[1] + o.yGap, p[2]}, {p[0], p[1] + o.yGap + len, p[2]}, a});
  }
  g.length = L;
  g.arrowLen = len;
  return g;
}

}  // namespace app
