// Curves for prescribed regions: a centripetal Catmull-Rom spline through control points and the ribbon primitives
// along it (a deck that follows a curve, with the distributed load on its top surface).
#pragma once

#include "topopt/solver.h"

#include <span>
#include <vector>

namespace topopt {

using Vec3 = std::array<double, 3>;

// Point at parameter u in [0, 1] of the centripetal Catmull-Rom spline (alpha = 0.5) through `points`.
Vec3 evalCatmullRom(std::span<const Vec3> points, double u);

// segments + 1 points along the spline at equal parameter steps.
std::vector<Vec3> sampleSpline(std::span<const Vec3> points, int segments = 32);

struct RibbonOptions {
  double width = 0.16;           // full width of the ribbon, domain units
  double thickness = 3.0 / 256;  // downwards from the polyline
  double headroom = 0;           // height of the void kept above it (0: none) ...
  double headroomWidthFrac = 1;  // ... and its width relative to the ribbon's
  Primitive::Role role = Primitive::Role::Solid;
  bool loaded = true;            // the top surface carries the distributed load
};
// One ribbon primitive per segment of the polyline `samples`.
std::vector<Primitive> ribbonPrimitives(std::span<const Vec3> samples, const RibbonOptions& options = {});

}  // namespace topopt
