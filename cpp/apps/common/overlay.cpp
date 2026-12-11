// Port of the recorder's overlay compositor. The arithmetic (doubles, order of operations, rounding into bytes)
// follows the original line by line, so that the composited frames are identical.
#include "common/overlay.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace app {
namespace {

using Rgb = std::array<double, 3>;
using P2 = std::optional<Vec3>;  // projected point (x, y, depth) or nothing

// Math.hypot of V8: scaled by the largest magnitude, Kahan summation
double hyp(std::initializer_list<double> v) {
  double m = 0;
  for (double x : v) m = std::max(m, std::fabs(x));
  if (m == 0) return 0;
  double sum = 0, comp = 0;
  for (double x : v) {
    const double n = std::fabs(x) / m, summand = n * n - comp, prelim = sum + summand;
    comp = (prelim - sum) - summand;
    sum = prelim;
  }
  return std::sqrt(sum) * m;
}
double jsRound(double x) { return std::floor(x + 0.5); }
uint8_t toU8(double v) { return v == v ? uint8_t(int64_t(v)) : 0; }  // typed-array store: truncate, wrap

void blendPixel(uint8_t* buf, int W, int H, int x, int y, double r, double g, double b, double a) {
  if (a <= 0 || x < 0 || x >= W || y < 0 || y >= H) return;
  uint8_t* p = buf + (size_t(y) * W + x) * 4;
  if (a >= 0.999) { p[0] = toU8(r); p[1] = toU8(g); p[2] = toU8(b); p[3] = 255; return; }
  const double ia = 1 - a;
  p[0] = toU8(jsRound(r * a + p[0] * ia));
  p[1] = toU8(jsRound(g * a + p[1] * ia));
  p[2] = toU8(jsRound(b * a + p[2] * ia));
  p[3] = 255;
}
double smoothstep(double e0, double e1, double x) {
  const double t = std::max(0.0, std::min(1.0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}
int imax(int a, double b) { return int(std::max(double(a), b)); }
int imin(int a, double b) { return int(std::min(double(a), b)); }

struct Halo { double pad; Rgb color; double alpha; };
// anti-aliased line segment with an optional halo for contrast
void drawSegment(uint8_t* buf, int W, int H, double x0, double y0, double x1, double y1, double width, const Rgb& c, double a, const Halo* halo) {
  const double dx = x1 - x0, dy = y1 - y0, len2 = dx * dx + dy * dy;
  if (len2 < 1e-6) return;
  const double pad = std::ceil(width + (halo ? halo->pad : 0) + 2);
  const int ix0 = imax(0, std::floor(std::min(x0, x1) - pad)), ix1 = imin(W - 1, std::ceil(std::max(x0, x1) + pad));
  const int iy0 = imax(0, std::floor(std::min(y0, y1) - pad)), iy1 = imin(H - 1, std::ceil(std::max(y0, y1) + pad));
  const double hw = width * 0.5;
  for (int y = iy0; y <= iy1; y++) {
    const double py = y + 0.5 - y0;
    for (int x = ix0; x <= ix1; x++) {
      const double px = x + 0.5 - x0;
      const double u = std::max(0.0, std::min(1.0, (px * dx + py * dy) / len2));
      const double d = hyp({px - u * dx, py - u * dy});
      if (halo) {
        const double ah = (1 - smoothstep(hw + halo->pad - 0.8, hw + halo->pad + 0.8, d)) * halo->alpha;
        if (ah > 0.002) blendPixel(buf, W, H, x, y, halo->color[0], halo->color[1], halo->color[2], ah);
      }
      const double al = (1 - smoothstep(hw - 0.7, hw + 0.7, d)) * a;
      if (al > 0.002) blendPixel(buf, W, H, x, y, c[0], c[1], c[2], al);
    }
  }
}
void drawPolyline(uint8_t* buf, int W, int H, const std::vector<P2>& pts, double width, const Rgb& c, double a, const Halo* halo) {
  for (size_t i = 0; i + 1 < pts.size(); i++) {
    if (!pts[i] || !pts[i + 1]) continue;
    drawSegment(buf, W, H, (*pts[i])[0], (*pts[i])[1], (*pts[i + 1])[0], (*pts[i + 1])[1], width, c, a, halo);
  }
}

struct HandleStyle { Rgb fill{255, 255, 255}, rim{29, 29, 31}, accent{42, 120, 214}; bool active = false, hover = false; double alpha = 1; };
// shaded sphere handle with drop shadow, rim and an optional ring when hovered or grabbed
void drawHandle(uint8_t* buf, int W, int H, double cx, double cy, double radius, const HandleStyle& s) {
  const double R = radius + (s.active ? 2.5 : s.hover ? 1.5 : 0);
  const double ringR = s.active ? R + 7.5 : s.hover ? R + 5.0 : 0;
  const double pad = std::ceil(std::max(R, ringR) + 8);
  const int ix0 = imax(0, std::floor(cx - pad)), ix1 = imin(W - 1, std::ceil(cx + pad));
  const int iy0 = imax(0, std::floor(cy - pad)), iy1 = imin(H - 1, std::ceil(cy + pad));
  const double rimW = s.active ? 2.8 : 2.2;
  for (int y = iy0; y <= iy1; y++) {
    const double dy = y + 0.5 - cy;
    for (int x = ix0; x <= ix1; x++) {
      const double dx = x + 0.5 - cx;
      const double d = hyp({dx, dy});
      // soft drop shadow slightly below-right
      const double ds = hyp({dx - 1.2, dy - 2.6});
      if (ds < R + 6) {
        const double sh = (1 - smoothstep(R - 1.0, R + 5.5, ds)) * 0.24 * s.alpha;
        if (sh > 0.002) blendPixel(buf, W, H, x, y, 16, 18, 22, sh);
      }
      // ring
      if (ringR > 0 && d < ringR + 2.5 && d > R - 1) {
        const double ringCov = (1 - smoothstep(ringR - 1.2, ringR + 1.2, d)) * smoothstep(R + 0.5, R + 2.5, d);
        if (ringCov > 0.002) blendPixel(buf, W, H, x, y, s.accent[0], s.accent[1], s.accent[2], ringCov * (s.active ? 0.55 : 0.35) * s.alpha);
      }
      // sphere body + rim
      if (d < R + 1.5) {
        const double bodyCov = 1 - smoothstep(R - 0.7, R + 0.7, d);
        const double innerR = R - rimW;
        const double innerCov = 1 - smoothstep(innerR - 0.7, innerR + 0.7, d);
        const double nx = dx / std::max(innerR, 1.0), ny = dy / std::max(innerR, 1.0);
        const double nz = std::sqrt(std::max(0.0, 1 - nx * nx - ny * ny));
        const double ndl = std::max(0.0, -0.45 * nx - 0.55 * ny + 0.70 * nz);
        const double shade = 0.78 + 0.22 * ndl;
        const double spec = std::pow(std::max(0.0, -0.35 * nx - 0.45 * ny + 0.82 * nz), 18) * 0.35;
        Rgb baseC = s.fill;
        if (s.active) for (int k = 0; k < 3; k++) baseC[k] = std::min(255.0, s.fill[k] * 0.22 + s.accent[k] * 0.78);
        const double sr = std::min(255.0, baseC[0] * shade + 255 * spec), sg = std::min(255.0, baseC[1] * shade + 255 * spec),
                     sb = std::min(255.0, baseC[2] * shade + 255 * spec);
        const Rgb rimCol = s.active ? Rgb{255, 255, 255} : s.rim;
        const double cr = rimCol[0] * (1 - innerCov) + sr * innerCov, cg = rimCol[1] * (1 - innerCov) + sg * innerCov,
                     cb = rimCol[2] * (1 - innerCov) + sb * innerCov;
        blendPixel(buf, W, H, x, y, cr, cg, cb, bodyCov * s.alpha);
      }
    }
  }
}

using Poly = std::vector<std::array<double, 2>>;
// signed distance to a polygon (negative inside)
double polySDF(double px, double py, const Poly& poly) {
  double minD2 = 1e30;
  bool inside = false;
  const size_t n = poly.size();
  for (size_t i = 0, j = n - 1; i < n; j = i++) {
    const double xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    const double dx = xi - xj, dy = yi - yj, len2 = dx * dx + dy * dy;
    const double t = len2 > 1e-9 ? std::max(0.0, std::min(1.0, ((px - xj) * dx + (py - yj) * dy) / len2)) : 0;
    const double qx = px - (xj + t * dx), qy = py - (yj + t * dy);
    const double d2 = qx * qx + qy * qy;
    if (d2 < minD2) minD2 = d2;
    if (((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi)) inside = !inside;
  }
  return (inside ? -1 : 1) * std::sqrt(minD2);
}

// pointer cursor with its tip at (cx, cy); grabbing: slightly smaller, with a ring around the tip
void drawCursor(uint8_t* buf, int W, int H, double cx, double cy, bool grabbing, const Rgb& accent, double scale, double alpha) {
  if (alpha <= 0.01) return;
  const double s = scale * (grabbing ? 0.90 : 1.0);
  if (grabbing) {
    const double rRing = 15 * scale;
    const double pad = std::ceil(rRing + 4);
    for (int y = imax(0, std::floor(cy - pad)); y <= imin(H - 1, std::ceil(cy + pad)); y++)
      for (int x = imax(0, std::floor(cx - pad)); x <= imin(W - 1, std::ceil(cx + pad)); x++) {
        const double d = hyp({x + 0.5 - cx, y + 0.5 - cy});
        const double ring = std::max(0.0, 1 - std::fabs(d - rRing) / 1.8);
        if (ring > 0.01) blendPixel(buf, W, H, x, y, accent[0], accent[1], accent[2], ring * 0.45 * alpha);
      }
  }
  static const double base[7][2] = {{0, 0}, {0, 22}, {5.4, 17.2}, {9.4, 25.5}, {12.6, 24.0}, {8.7, 15.8}, {15.4, 15.4}};
  Poly poly;
  for (const auto& p : base) poly.push_back({cx + p[0] * s, cy + p[1] * s});
  const int ix0 = imax(0, std::floor(cx - 6 * s)), ix1 = imin(W - 1, std::ceil(cx + 22 * s));
  const int iy0 = imax(0, std::floor(cy - 6 * s)), iy1 = imin(H - 1, std::ceil(cy + 32 * s));
  const double borderW = 1.9 * s;
  const Rgb fillCol = grabbing ? Rgb{jsRound(accent[0] * 0.88), jsRound(accent[1] * 0.88), jsRound(accent[2] * 0.88)} : Rgb{20, 20, 23};
  for (int y = iy0; y <= iy1; y++) {
    for (int x = ix0; x <= ix1; x++) {
      const double ds = polySDF(x + 0.5 - 1.5 * s, y + 0.5 - 2.6 * s, poly);  // soft shadow
      if (ds < borderW + 5.0 * s) {
        const double sh = (1 - smoothstep(borderW - 1.0, borderW + 4.5 * s, ds)) * 0.28 * alpha;
        if (sh > 0.002) blendPixel(buf, W, H, x, y, 0, 0, 0, sh);
      }
      const double d = polySDF(x + 0.5, y + 0.5, poly);
      if (d < borderW + 1.2) {
        const double outCov = 1 - smoothstep(borderW - 0.6, borderW + 0.7, d);
        const double inCov = 1 - smoothstep(-0.6, 0.7, d);
        blendPixel(buf, W, H, x, y, 255 * (1 - inCov) + fillCol[0] * inCov, 255 * (1 - inCov) + fillCol[1] * inCov, 255 * (1 - inCov) + fillCol[2] * inCov,
                   outCov * alpha);
      }
    }
  }
}

void drawFilledPoly(uint8_t* buf, int W, int H, const Poly& poly, const Rgb& c, double a) {
  if (a <= 0.002 || poly.size() < 3) return;
  const double inf = std::numeric_limits<double>::infinity();
  double x0 = inf, x1 = -inf, y0 = inf, y1 = -inf;
  for (const auto& p : poly) {
    if (p[0] < x0) x0 = p[0];
    if (p[0] > x1) x1 = p[0];
    if (p[1] < y0) y0 = p[1];
    if (p[1] > y1) y1 = p[1];
  }
  const int ix0 = imax(0, std::floor(x0 - 1.5)), ix1 = imin(W - 1, std::ceil(x1 + 1.5));
  const int iy0 = imax(0, std::floor(y0 - 1.5)), iy1 = imin(H - 1, std::ceil(y1 + 1.5));
  for (int y = iy0; y <= iy1; y++) {
    const double py = y + 0.5;
    for (int x = ix0; x <= ix1; x++) {
      const double d = polySDF(x + 0.5, py, poly);
      if (d < 1.0) {
        const double cov = (1 - smoothstep(-0.65, 0.65, d)) * a;
        if (cov > 0.002) blendPixel(buf, W, H, x, y, c[0], c[1], c[2], cov);
      }
    }
  }
}

P2 proj(const OverlayBasis& B, const Vec3& p) {
  Vec3 out;
  return overlayProject(B, p, out) ? P2(out) : P2();
}

// distributed-load glyph: thin downward arrows onto the deck
void drawDistributedLoad(uint8_t* buf, int W, int H, const OverlayBasis& B, const LoadGlyph& lg, double alpha, double scale) {
  if (alpha <= 0.01 || lg.arrows.empty()) return;
  const Rgb col{192, 92, 86};
  const double lineW = 1.35 * scale;
  struct Item { Vec3 tip, tail; double a; };
  std::vector<Item> items;
  for (const auto& ar : lg.arrows) {
    const P2 tip = proj(B, ar.tip), tail = proj(B, ar.tail);
    if (!tip || !tail) continue;
    items.push_back({*tip, *tail, ar.alpha * alpha});
  }
  std::stable_sort(items.begin(), items.end(), [](const Item& u, const Item& v) { return u.tip[2] > v.tip[2]; });  // back to front
  const double arrowLenW = std::max(lg.arrowLen != 0 ? lg.arrowLen : 0.12, 1e-4);
  const double headLenW = std::min(0.032, 0.30 * arrowLenW);
  for (const Item& it : items) {
    const double dx = it.tip[0] - it.tail[0], dy = it.tip[1] - it.tail[1];
    const double lenPx = hyp({dx, dy});
    if (lenPx < 2.0) continue;
    const double ux = dx / lenPx, uy = dy / lenPx, px = -uy, py = ux;
    const double headPx = std::max(4.5 * scale, std::min(lenPx * 0.45, (headLenW / arrowLenW) * lenPx));
    const double halfW = headPx * 0.36;
    const double bx = it.tip[0] - ux * headPx, by = it.tip[1] - uy * headPx;
    const double startOff = std::min(lineW * 0.65, lenPx * 0.15);
    drawSegment(buf, W, H, it.tail[0] + ux * startOff, it.tail[1] + uy * startOff, bx + ux * 0.4, by + uy * 0.4, lineW, col, 0.66 * it.a, nullptr);
    drawFilledPoly(buf, W, H, {{it.tip[0], it.tip[1]}, {bx + px * halfW, by + py * halfW}, {bx - px * halfW, by - py * halfW}}, col, 0.84 * it.a);
  }
}

}  // namespace

OverlayBasis overlayBasis(const topopt::Camera& cam, double W, double H, double Lx, double Lz) {
  const Vec3 tgt = cam.target ? *cam.target : Vec3{Lx / 2, 0.45, Lz / 2};
  const double c = std::cos(cam.el);
  const Vec3 eye{tgt[0] + cam.dist * c * std::sin(cam.az), tgt[1] + cam.dist * std::sin(cam.el), tgt[2] + cam.dist * c * std::cos(cam.az)};
  auto nrm = [](const Vec3& a) { double l = hyp({a[0], a[1], a[2]}); if (l == 0) l = 1; return Vec3{a[0] / l, a[1] / l, a[2] / l}; };
  auto cross = [](const Vec3& a, const Vec3& b) { return Vec3{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; };
  const Vec3 fw = nrm({tgt[0] - eye[0], tgt[1] - eye[1], tgt[2] - eye[2]});
  const Vec3 rt = nrm(cross(fw, {0, 1, 0}));
  const Vec3 up = cross(rt, fw);
  return {eye, fw, rt, up, std::tan((cam.fov != 0 ? cam.fov : 32.0) * 3.141592653589793 / 360), W, H};
}

bool overlayProject(const OverlayBasis& B, const Vec3& p, Vec3& out) {
  const Vec3 q{p[0] - B.eye[0], p[1] - B.eye[1], p[2] - B.eye[2]};
  auto dot = [](const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
  const double z = dot(q, B.fw);
  if (z < 1e-3) return false;
  out = {(dot(q, B.rt) / (z * B.t * B.W / B.H) + 1) * 0.5 * B.W, (1 - dot(q, B.up) / (z * B.t)) * 0.5 * B.H, z};
  return true;
}

void drawFootbridgeOverlay(uint8_t* buf, int W, int H, const topopt::Camera& cam, const FootbridgeOverlay& o, double Lx, double Lz) {
  const OverlayBasis B = overlayBasis(cam, W, H, Lx, Lz);
  // the load glyph goes under the spline and the handles
  if (o.loadGlyph && o.loadAlpha > 0.01) drawDistributedLoad(buf, W, H, B, *o.loadGlyph, o.loadAlpha, o.scale);
  if (o.uiAlpha > 0.01) {
    std::vector<P2> s2d;
    for (const Vec3& p : o.samples) s2d.push_back(proj(B, p));
    const Halo halo{1.6 * o.scale, {255, 255, 255}, 0.68 * o.uiAlpha};
    drawPolyline(buf, W, H, s2d, 2.8 * o.scale, {24, 96, 206}, 0.92 * o.uiAlpha, &halo);
    // fixed end points as small muted dots
    for (size_t idx : {size_t(0), o.points.size() - 1}) {
      const P2 p2 = proj(B, o.points[idx]);
      if (p2) drawHandle(buf, W, H, (*p2)[0], (*p2)[1], 4.5 * o.scale, {{235, 236, 240}, {95, 98, 108}, {42, 120, 214}, false, false, 0.78 * o.uiAlpha});
    }
    // draggable inner control points, back to front
    struct Hd { int i; Vec3 p2; };
    std::vector<Hd> handles;
    for (size_t i = 1; i + 1 < o.points.size(); i++) {
      const P2 p2 = proj(B, o.points[i]);
      if (p2) handles.push_back({int(i), *p2});
    }
    std::stable_sort(handles.begin(), handles.end(), [](const Hd& a, const Hd& b) { return a.p2[2] > b.p2[2]; });
    for (const Hd& h : handles)
      drawHandle(buf, W, H, h.p2[0], h.p2[1], 9.0 * o.scale, {{255, 255, 255}, {26, 28, 34}, {42, 120, 214}, o.activeHandle == h.i, o.hoverHandle == h.i, o.uiAlpha});
    if (o.clearBox && o.clearBox->enabled) {
      const P2 p2 = proj(B, {o.clearBox->cx, o.clearBox->cy, o.clearBox->cz});
      if (p2) drawHandle(buf, W, H, (*p2)[0], (*p2)[1], 9.2 * o.scale, {{255, 244, 235}, {195, 76, 16}, {230, 96, 22}, o.activeBox, o.hoverBox, o.uiAlpha});
    }
  }
  if (o.cursor && o.cursor->alpha > 0.01)
    drawCursor(buf, W, H, o.cursor->x, o.cursor->y, o.cursor->grabbing, o.activeBox ? Rgb{230, 96, 22} : Rgb{42, 120, 214}, o.cursor->scale * o.scale, o.cursor->alpha);
}

}  // namespace app
