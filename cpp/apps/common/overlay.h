// Anti-aliased 2D overlay drawn on the CPU into an RGBA8 frame: the footbridge's distributed-load glyph, the deck's
// spline with its control handles, the clearance-box handle and a cursor sprite. Used by the recorder (the
// interactive frontends draw their handles themselves).
#pragma once

#include "common/footbridge.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace app {

struct OverlayBasis { Vec3 eye, fw, rt, up; double t, W, H; };
OverlayBasis overlayBasis(const topopt::Camera& cam, double W, double H, double Lx = 2, double Lz = 1);
// window coordinates (x, y) and depth z of a point; false behind the camera
bool overlayProject(const OverlayBasis& B, const Vec3& p, Vec3& out);

struct OverlayCursor { double x = 0, y = 0; bool grabbing = false; double alpha = 1, scale = 1.15; };
struct FootbridgeOverlay {
  std::vector<Vec3> samples;  // deck centerline
  std::vector<Vec3> points;   // control points
  const LoadGlyph* loadGlyph = nullptr;
  double loadAlpha = 1;
  std::optional<ClearBox> clearBox;
  int activeHandle = -1, hoverHandle = -1;
  bool activeBox = false, hoverBox = false;
  std::optional<OverlayCursor> cursor;
  double uiAlpha = 1, scale = 1;
};
void drawFootbridgeOverlay(uint8_t* rgba, int W, int H, const topopt::Camera& cam, const FootbridgeOverlay& o, double Lx = 2, double Lz = 1);

}  // namespace app
