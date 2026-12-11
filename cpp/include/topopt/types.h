// Shared types of the topopt library (solver + volume renderer on WebGPU).
//
// Coordinates: the design domain is a box of nx x ny x nz cells with y up. "Domain units" scale it so that its height
// is 1: the box spans [0, nx/ny] x [0, 1] x [0, nz/ny]. Supports and loads are given in normalized coordinates, where
// every axis runs from 0 to 1.
#pragma once

#include <webgpu/webgpu_cpp.h>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>

namespace topopt {

struct Grid {
  uint32_t nx = 0, ny = 0, nz = 0;  // cells
  uint64_t cells() const { return uint64_t(nx) * ny * nz; }
  double lx() const { return double(nx) / ny; }  // domain size in domain units (height 1)
  double lz() const { return double(nz) / ny; }
};

// A clamped region: the box [x0, x1] x [y0, y1] x [z0, z1] in normalized coordinates. Nodes inside are fixed in the
// chosen directions.
struct Support {
  std::array<double, 6> rect{0, 0, 0, 0, 1, 1};  // x0, y0, z0, x1, y1, z1
  bool fixX = true, fixY = true, fixZ = true;
};

// A downward patch load: centre (cx, cy, cz), full widths w (x) and wz (z; negative: same length as w in domain
// units), all normalized; total force F.
struct Load {
  double cx = 0.5, cy = 0.5, cz = 0.5;
  double w = 0.06;
  double wz = -1;
  double F = 1;
};

// Orbit camera around `target` (domain units; default: the middle of the domain at height 0.45).
struct Camera {
  double az = 0.75, el = 0.36;  // radians
  double dist = 3.1;            // domain units
  double fov = 30;              // vertical field of view, degrees
  std::optional<std::array<double, 3>> target;
  double sigma = 12, power = 8;      // opacity model: extinction sigma * phi^power per cell
  std::optional<double> exposure;    // studio look; default: StudioOptions::exposure
};

// Profiling hook: called with the name of a GPU stage ("pack", "grad", "march", ...) when its pass is created.
// Return the timestamp writes for that pass, or nullptr for none. The pointer must stay valid until the call that
// received the hook returns.
using PassTimestamps = std::function<const wgpu::PassTimestampWrites*(const char* stage)>;

}  // namespace topopt
