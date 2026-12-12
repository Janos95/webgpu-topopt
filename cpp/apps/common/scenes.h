// The demo scenes (as on the web page), shared by the frontends. Normalized coordinates, y up.
#pragma once

#include "common/footbridge.h"
#include "topopt/topopt.h"

#include <string>
#include <vector>

namespace app {

struct Scene {
  std::string key, name;
  bool footbridge = false;  // the deck is a spline ribbon with a distributed load (see common/footbridge.h)
  std::vector<topopt::Support> supports;
  topopt::Load load;        // patch load (not used by the footbridge)
  double gamma = 0.35;      // perimeter weight tuned for the scene
  double volPenalty = 36;
  int loadPad = 0;          // cells of solid pad under the patch load (0: none)
  topopt::Camera cam;       // start view
};

inline std::vector<topopt::Support> corners4(std::array<double, 6> (*f)(bool, bool)) {
  std::vector<topopt::Support> v;
  for (int k = 0; k < 4; k++) v.push_back({f(k >> 1, k & 1)});
  return v;
}

// Scenes for a domain of Lx x 1 x Lz (2 x 1 x 1 for the 2n x n x n grids).
inline const std::vector<Scene>& scenes(double Lx = 2, double Lz = 1) {
  static std::vector<Scene> all;
  static double forLx = 0, forLz = 0;
  if (!all.empty() && forLx == Lx && forLz == Lz) return all;
  forLx = Lx; forLz = Lz;
  auto cam = [](double el, double dist) { topopt::Camera c; c.az = 0.75; c.el = el; c.dist = dist; c.fov = 32; return c; };
  const FootbridgeConfig fb = defaultFootbridgeConfig(Lx, Lz);
  all = {
      {"base", "Cantilever", false, {{{0, 0, 0, 0, 1, 1}}}, {0.92, 0.5, 0.5, 0.06, -1, 1}, 0.35, 36, 0, cam(0.36, 3.1)},
      {"corners", "Four corner supports", false,
       corners4([](bool a, bool b) { return std::array<double, 6>{0, a ? 0.82 : 0, b ? 0.82 : 0, 0, a ? 1 : 0.18, b ? 1 : 0.18}; }),
       {0.92, 0.5, 0.5, 0.06, -1, 1}, 0.18, 36, 0, cam(0.36, 3.1)},
      {"deck", "Bridge deck", false,
       corners4([](bool a, bool b) { return std::array<double, 6>{a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1}; }),
       {0.5, 1, 0.5, 0.96, 0.96, 1}, 0.14, 36, 2, cam(0.30, 3.8)},
      {"footbridge", "Footbridge", true, fb.supports, {}, fb.gamma, fb.volPenalty, 0, fb.cam},
  };
  return all;
}

inline const Scene* findScene(const std::string& key) {
  for (const Scene& s : scenes()) if (s.key == key) return &s;
  return nullptr;
}

// Solver options that the demos share; a frontend sets them (command line, URL) before it creates a solver.
struct DemoOptions {
  bool sparse = true;     // sparse updates while the state is calm (SolverParams::sparse)
  int coarseStart = 200;  // updates of the opening that run at half the resolution (SolverParams::coarseStart)
  // Coarse phases that last until the coarse grid's objective stands still (SolverParams::coarseAdaptTol; coarseStart
  // and coarseOnMove are then the longest ones). Off: the coarse grid keeps finding layouts with a lower objective
  // for a long time (340 updates in the opening of the cantilever), but they have fewer members than the full
  // grid's. With 5e-4 the sessions take 20 to 30% less GPU time and settle up to 1% lower, and the cantilever has
  // three holes instead of five.
  double coarseAdaptTol = 0;
  int coarseAdaptMinStart = 100, coarseAdaptMinMove = 60;  // the shortest opening / phase after a move
  // Of those, at a quarter of the resolution (SolverParams::coarseStart2). Off: it reaches the same objective sooner
  // (and settles about 1% lower), but its designs are visibly simpler than those of an opening at half the resolution.
  int coarseStart2 = 0;
  // Updates at half the resolution after the last move of the load or the regions (SolverParams::coarseOnMove): the
  // coarse grid follows the drag and takes the first 40 updates of the rearrangement, the full grid decides the
  // layout. More of them reach a given objective sooner (with 100 the sessions take 5 to 20% less GPU time, with 200
  // the deck is at J = 4.31 one second after its load drag instead of three), but then the layout is the
  // half-resolution grid's, which has fewer members: from 60 on the deck's two arches come out unequal.
  int coarseOnMove = 40;
  int takeoverSharpen = 1;  // the full grid's start design: interfaces narrowed to its width (SolverParams::takeoverSharpen)
  bool takeoverScale = true;  // and its start displacement scaled to its energy minimum (SolverParams::takeoverScale)
  double coarseVoidStrip = 4; // the void beside a ribbon on the coarse grid, in its cells (SolverParams::coarseVoidStrip)
  bool deferShow = true;      // the frontends call Solver::encodeShow once per frame (SolverParams::deferShow)
  // While a coarse grid runs, the picture is its design interpolated linearly between the coarse cell centres
  // (SolverParams::coarseShowLinear; the owner's decision of 2026-12-11: that is an honest display of the coarse
  // iterate). false: every coarse cell as its eight cells, which looks ribbed (the page: ?coarseview=blocks).
  bool coarseShowLinear = true;
  // Sparse updates (SolverParams::sparsePeriod, sparseRebuild, sparseCalm). Large moves of the design happen on the
  // coarse grid now, so the full grid's sparse updates can be used more freely than the library's defaults do: a
  // dense update every 16th, the active set rebuilt after every 4th sparse update, and sparse whenever the gate is open.
  int sparsePeriod = 16, sparseRebuild = 4;
  // The active set reaches one brick (4 cells) beyond the bricks that hold material instead of two
  // (SolverParams::sparseRings): the design moves by less than a cell per update and the set is rebuilt every 4th.
  int sparseRings = 1;
  double sparseCalm = 1.0;
  // A sparse update that leaves the gate closed by a factor of at most 4 is followed by another sparse update (one
  // more state step on the active tiles), twice in a row at most, before dense updates take over
  // (SolverParams::sparseStay).
  double sparseStay = 4;
  // The active set is also rebuilt when a sparse state step finds its direction more than 20 times as stiff as its
  // residual says (2 to 8 is normal): the sign that the design has reached the edge of the set
  // (SolverParams::sparseRebuildRatio).
  double sparseRebuildRatio = 20;
  // In sparse updates the first coarse level holds its nodes outside the active set too, like the full grid does
  // (SolverParams::sparseCoarseMasks): the multigrid correction then fits the problem that the sparse state step
  // solves, and the gate closes a third to half as often after a hand-back.
  int sparseCoarseMasks = 1;
  // While the state's energy error is below a twentieth of the gate's tolerance, only every third update on the
  // full grid has a state step (SolverParams::stateEvery, stateSkipTol).
  int stateEvery = 3;
  // The design moves while the relative energy error of the state is below this (SolverParams::gateEnergy). The
  // library's default is 1e-3; the demos take 1e-2: fewer updates in which the design waits for the state after a
  // step or a move of the load, and the designs it settles into are equivalent.
  double gateEnergy = 1e-2;
  // In the eight updates of the half-resolution grid after a move of the controls, the design moves only below a
  // tenth of that error, and such an update takes up to four CG steps to get there (SolverParams::gateOnMove): at
  // 1e-2 the design steps of a drag answer to the state's error after every move, and the thin members flicker.
  double gateOnMove = 1e-3;
};
inline DemoOptions& demoOptions() { static DemoOptions o; return o; }

// Solver parameters of a scene. The footbridge needs f32 work vectors in the state solver, so it cannot share a
// solver with the other scenes (f16Krylov is fixed at construction).
inline topopt::SolverParams solverParams(const Scene& sc, topopt::SolverParams p = {}) {
  p.gamma = sc.gamma; p.volPenalty = sc.volPenalty; p.loadPad = sc.loadPad; p.f16Krylov = !sc.footbridge;
  p.sparse = demoOptions().sparse; p.coarseStart = demoOptions().coarseStart;
  p.coarseStart2 = demoOptions().coarseStart2; p.coarseOnMove = demoOptions().coarseOnMove;
  p.coarseAdaptTol = demoOptions().coarseAdaptTol; p.coarseAdaptMinStart = demoOptions().coarseAdaptMinStart; p.coarseAdaptMinMove = demoOptions().coarseAdaptMinMove;
  p.takeoverSharpen = demoOptions().takeoverSharpen; p.takeoverScale = demoOptions().takeoverScale;
  p.coarseVoidStrip = demoOptions().coarseVoidStrip; p.deferShow = demoOptions().deferShow; p.coarseShowLinear = demoOptions().coarseShowLinear;
  p.sparsePeriod = demoOptions().sparsePeriod; p.sparseRebuild = demoOptions().sparseRebuild; p.sparseCalm = demoOptions().sparseCalm;
  p.stateEvery = demoOptions().stateEvery; p.sparseStay = demoOptions().sparseStay; p.sparseRebuildRatio = demoOptions().sparseRebuildRatio;
  p.sparseCoarseMasks = demoOptions().sparseCoarseMasks; p.sparseRings = demoOptions().sparseRings;
  p.gateEnergy = demoOptions().gateEnergy; p.gateOnMove = demoOptions().gateOnMove;
  return p;
}

// The footbridge while it is being edited: control points and clearance box, with the derived geometry.
struct FootbridgeState {
  FootbridgeConfig cfg;
  std::vector<Vec3> samples;  // deck centerline
  LoadGlyph glyph;
  std::vector<topopt::Primitive> prims;
  void rebuild(uint32_t ny) {
    FootbridgePrimitives b = buildFootbridgePrimitives(cfg, ny);
    prims = std::move(b.prims);
    samples = std::move(b.samples);
    glyph = sampleDistributedLoad(cfg.points, cfg.loadGlyph);
  }
  // the handles' limits (as on the page)
  void movePoint(size_t i, const Vec3& p, double Lx, double Lz) {
    cfg.points[i] = {std::min(Lx - 0.16, std::max(0.16, p[0])), std::min(0.98, std::max(0.24, p[1])), std::min(Lz - 0.16, std::max(0.16, p[2]))};
  }
  void moveBox(const Vec3& p, double Lx, double Lz) {
    cfg.clearBox.cx = std::min(Lx - 0.25, std::max(0.25, p[0]));
    cfg.clearBox.cy = std::min(0.75, std::max(cfg.clearBox.sy / 2, p[1]));
    cfg.clearBox.cz = std::min(Lz + 0.75, std::max(-0.55, p[2]));
  }
  topopt::ViewExtras viewExtras(bool highlight) const {
    topopt::ViewExtras e;
    e.loadArrows = false;
    if (cfg.clearBox.enabled) e.clearBox = topopt::ViewExtras::Box{cfg.clearBox.lo(), cfg.clearBox.hi(), highlight};
    return e;
  }
};

}  // namespace app
