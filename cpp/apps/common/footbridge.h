// The footbridge example scene: a deck that follows a spline through draggable control points, carrying a
// distributed load, on four small footings, with a movable clearance box that the structure has to avoid.
// The scene and its 2D load glyph live here, in the frontends; the library only knows primitives and regions.
#pragma once

#include "topopt/topopt.h"

#include <vector>

namespace app {

using topopt::Vec3;

struct ClearBox {
  bool enabled = true;
  double cx = 0, cy = 0, cz = 0, sx = 0, sy = 0, sz = 0;  // centre and size, domain units
  Vec3 lo() const { return {cx - sx / 2, cy - sy / 2, cz - sz / 2}; }
  Vec3 hi() const { return {cx + sx / 2, cy + sy / 2, cz + sz / 2}; }
};

struct LoadGlyphOptions {
  double spacing = 0.13, arrowLen = 0.125, yGap = 0.015, endMargin = 0.02, refLength = 1.96;
  bool proportional = true;
  int substeps = 128;
};

struct FootbridgeConfig {
  std::vector<topopt::Support> supports;
  std::vector<Vec3> points;  // spline control points (the two ends are fixed, the inner ones are handles)
  double deckWidth = 0.46;
  int deckThickCells = 1;
  double headroom = 0.06, headroomWidthFrac = 1.05;
  int segments = 32;
  double totalF = 1.0;
  ClearBox clearBox;
  double volPenalty = 36, gamma = 0.14;
  LoadGlyphOptions loadGlyph;
  topopt::Camera cam;
};
// Domain Lx x 1 x Lz (2 x 1 x 1 for the 2n x n x n grids).
FootbridgeConfig defaultFootbridgeConfig(double Lx = 2, double Lz = 1);

struct FootbridgePrimitives {
  std::vector<topopt::Primitive> prims;  // the clearance box (void) first, then the deck segments (solid, loaded)
  std::vector<Vec3> samples;             // the deck's centerline
};
// ny: grid height in cells (the deck is deckThickCells cells thick).
FootbridgePrimitives buildFootbridgePrimitives(const FootbridgeConfig& cfg, uint32_t ny);

// Distributed-load glyph along the deck: downward arrows at even arc-length spacing around its middle. The
// outermost pair fades in or out while a drag changes the deck's length.
struct LoadGlyph {
  struct Arrow { Vec3 tip, tail; double alpha; };
  double length = 0, arrowLen = 0;
  std::vector<Arrow> arrows;
};
LoadGlyph sampleDistributedLoad(const std::vector<Vec3>& points, const LoadGlyphOptions& options);

}  // namespace app
