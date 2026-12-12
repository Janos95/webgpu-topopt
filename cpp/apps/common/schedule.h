// How many optimizer updates a frame runs: the page's policy, shared by the frontends that play like the page (the web
// page and the recorder).
//
// A frame has a budget of GPU time (14 ms by default, for a 60 Hz display). The number of updates in a frame is that
// budget, less the cost of the render, over what an update cost in earlier frames on the grid that runs now; at
// least 1 and at most 16, and fractions carry over to the next frame. The two grids of the solver (the full one, and
// the half-resolution one of the opening and after a move of the controls) are measured separately, since their
// updates differ by a factor of about six. The budget shrinks while frames get dropped and grows back otherwise.
#pragma once

#include "topopt/topopt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace app {

struct UpdateScheduler {
  double targetMs = 14, budget = 14;  // GPU ms per frame: what the host asked for, and what the policy allows now
  double manualK = -1;                // > 0: this many updates per frame instead (fractions allowed)
  double kf = 1, acc = 0;             // updates per frame, and the fraction carried over
  double cEst = -1, rEst = -1;        // the cost of an update on the grid that runs now; of a frame without updates
  double cGrid[2] = {-1, -1};         // the cost of an update on the full grid [0] and on the coarse grid [1]
  bool coarseNow = false;

  void setTarget(double ms) { targetMs = budget = ms; }
  void setManual(double k) { manualK = k; if (k > 0) kf = k; }

  // updates per frame for the grid that runs now, from what an update on it cost in earlier frames (while one of the
  // grids has not been measured, the other one's cost stands in)
  void chooseK() {
    if (manualK > 0) return;
    double c = cGrid[coarseNow ? 1 : 0];
    if (c < 0) { const double o = cGrid[coarseNow ? 0 : 1]; if (o > 0) c = coarseNow ? o / 6 : o * 6; }
    if (c < 0) return;
    cEst = c;
    kf = std::min(16.0, std::max(1.0, (budget - (rEst < 0 ? 1 : rEst)) / c));
  }
  // ms: GPU time of a frame that ran k updates and rendered; grid: 0 full, 1 coarse, -1 when the grid changed within
  // the frame
  void measured(double ms, uint32_t k, int grid) {
    if (!(ms > 0) || ms > 500) return;
    if (k == 0) { rEst = rEst < 0 ? ms : 0.9 * rEst + 0.1 * ms; return; }
    if (grid < 0) return;
    const double c = std::max(0.1, (ms - (rEst < 0 ? 1 : rEst)) / k);
    double& e = cGrid[grid];
    e = e < 0 ? c : 0.8 * e + 0.2 * c;
    chooseK();
  }
  // start of a frame: the number of updates to encode (0 while the optimizer is paused)
  uint32_t beginFrame(bool onCoarseGrid, bool running) {
    if (onCoarseGrid != coarseNow) { coarseNow = onCoarseGrid; acc = 0; chooseK(); }
    uint32_t k = 0;
    if (running) { acc += kf; k = uint32_t(std::floor(acc)); acc -= k; }
    return k;
  }
  // every half second: frames shown and display refreshes per second in that window; settled: the scene has been
  // running for 1.5 s (the frames before say nothing about what the budget should be)
  void window(double fps, double refreshRate, bool settled) {
    if (manualK > 0) return;
    if (fps < 0.92 * refreshRate) { if (settled) budget = std::max(std::min(6.0, targetMs), budget * 0.9); }
    else if (fps > 0.97 * refreshRate) budget = std::min(targetMs, budget + 0.25);
  }
};

// Encodes a frame's updates. They end where the solver changes its grid (the next frame's count is the other
// grid's): k becomes the number encoded. Returns the grid they ran on: 0 full, 1 coarse, -1 both.
inline int encodeUpdates(topopt::Solver& solver, const wgpu::CommandEncoder& enc, bool coarseNow, uint32_t& k) {
  int grid = coarseNow ? 1 : 0;
  for (uint32_t i = 0; i < k; i++) {
    solver.encodeStep(enc);
    if (solver.onCoarseGrid() != coarseNow) { grid = i == 0 ? (coarseNow ? 0 : 1) : -1; k = i + 1; break; }
  }
  return grid;
}

}  // namespace app
