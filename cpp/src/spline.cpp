#include "topopt/spline.h"

#include "jsnum.h"

#include <algorithm>
#include <cmath>

namespace topopt {

Vec3 evalCatmullRom(std::span<const Vec3> pts, double u) {
  const size_t n = pts.size();
  if (n == 0) return {0, 0, 0};
  if (n == 1) return pts[0];
  const double uc = std::max(0.0, std::min(1.0, u));
  const size_t segs = n - 1;
  const double scaled = uc * double(segs);
  const size_t i = std::min(segs - 1, size_t(std::floor(scaled)));
  const double s = scaled - double(i);
  const Vec3 p1 = pts[i], p2 = pts[i + 1];
  const Vec3 p0 = i > 0 ? pts[i - 1] : Vec3{2 * p1[0] - p2[0], 2 * p1[1] - p2[1], 2 * p1[2] - p2[2]};
  const Vec3 p3 = i + 2 < n ? pts[i + 2] : Vec3{2 * p2[0] - p1[0], 2 * p2[1] - p1[1], 2 * p2[2] - p1[2]};
  auto dist = [](const Vec3& a, const Vec3& b) { return jsnum::hypot({b[0] - a[0], b[1] - a[1], b[2] - a[2]}); };
  const double t0 = 0;
  const double t1 = t0 + std::sqrt(std::max(dist(p0, p1), 1e-6));
  const double t2 = t1 + std::sqrt(std::max(dist(p1, p2), 1e-6));
  const double t3 = t2 + std::sqrt(std::max(dist(p2, p3), 1e-6));
  const double t = t1 + s * (t2 - t1);
  auto lerp3 = [t](const Vec3& a, const Vec3& b, double ta, double tb) {
    const double w = (t - ta) / std::max(tb - ta, 1e-9);
    const double mw = 1 - w;
    return Vec3{mw * a[0] + w * b[0], mw * a[1] + w * b[1], mw * a[2] + w * b[2]};
  };
  const Vec3 A1 = lerp3(p0, p1, t0, t1), A2 = lerp3(p1, p2, t1, t2), A3 = lerp3(p2, p3, t2, t3);
  const Vec3 B1 = lerp3(A1, A2, t0, t2), B2 = lerp3(A2, A3, t1, t3);
  return lerp3(B1, B2, t1, t2);
}

std::vector<Vec3> sampleSpline(std::span<const Vec3> pts, int segments) {
  std::vector<Vec3> out;
  out.reserve(size_t(segments) + 1);
  for (int k = 0; k <= segments; k++) out.push_back(evalCatmullRom(pts, double(k) / segments));
  return out;
}

std::vector<Primitive> ribbonPrimitives(std::span<const Vec3> samples, const RibbonOptions& o) {
  std::vector<Primitive> prims;
  for (size_t k = 0; k + 1 < samples.size(); k++) {
    Primitive p;
    p.kind = Primitive::Kind::Ribbon;
    p.role = o.role;
    p.a = samples[k];
    p.b = samples[k + 1];
    p.r = o.width / 2;
    p.t = o.thickness;
    p.headroom = o.headroom;
    p.headroomWidthFrac = o.headroomWidthFrac;
    p.flags = o.loaded ? Primitive::kLoaded : 0;
    prims.push_back(p);
  }
  return prims;
}

}  // namespace topopt
