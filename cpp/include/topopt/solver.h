// Realtime 3D phase-field topology optimization (minimum compliance) on a regular hex grid.
//
// Model (Penzler, Rumpf, Wirth): a phase field phi per cell with stiffness emin + (e0 - emin) * max(phi, 0)^2,
// volume cost volPenalty * mean(phi^2), a Modica-Mortola perimeter term (weight gamma, interface parameter eps in
// cells) and no bounds on phi. An optional solid pad (phi = 1) under the load patch.
// Each update does one preconditioned CG step on the elastic state (geometric multigrid, matrix-free Q1 elements,
// f16-packed work vectors) and, while the state is accurate enough, one majorize-minimize step on phi along a
// smoothed gradient. Everything runs in compute passes; nothing is read back.
//
// The solver has no window and no event loop. It records an update into the host's command encoder:
//   topopt::Solver s(device, {256, 128, 128}, {.gamma = 0.35});
//   s.setScene(supports);
//   s.setLoad(load);
//   s.init();                                  // a few GPU round trips: call update() until ready()
//   while (!s.ready()) { instance.ProcessEvents(); s.update(); }
//   s.encodeStep(encoder);                     // one update; submit the encoder whenever you like
// init() and requestStats() submit small command buffers of their own (they need readbacks); nothing else does.
// The host keeps the WebGPU event loop going (instance.ProcessEvents() natively; the browser does it on the web).
//
// Grid: nx, ny, nz cells, each divisible by 4 at least (the multigrid halves the grid until it has at most 200
// unknowns; sizes like 2n x n x n with n = 32 ... 256 work). The largest buffer holds 3 floats per node, so the
// device needs matching maxBufferSize / maxStorageBufferBindingSize limits for large grids.
#pragma once

#include "topopt/types.h"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace topopt {

struct SolverParams {
  // objective
  double volPenalty = 36;  // weight of the volume cost mean(phi^2)
  double gamma = 0.35;     // perimeter weight (relative to the domain height); smaller: finer structures
  double eps = 0.95;       // interface parameter in cells (about 2.8 cells from 10% to 90%)
  int loadPad = 0;         // thickness in cells of a solid pad at the load patch (0: none)
  // material
  double nu = 0.3;                 // Poisson ratio
  double emin = 1e-4, e0 = 1;      // stiffness of void and of solid
  double phi0 = 0.5;               // uniform start value
  // optimizer (the defaults are what the web page runs)
  std::array<double, 4> mmSteps{1, 0.5, 0.25, 0.125};  // trial step lengths of the design update
  double mmMove = 1;
  double gateEnergy = 1e-3;  // the design moves only while the relative energy error of the state is below this
  double scaleMax = 1;
  double sdsTau = 0.15;      // step scale of the smoothed-gradient direction
};

// Objective and state diagnostics, from the solver's scalar slots (one update old at most).
struct Stats {
  double J = 0;         // objective estimate: compliance / reference compliance + volume + perimeter
  double C = 0;         // compliance relative to the uniform start design
  double vol = 0, per = 0;
  double volFrac = 0;   // mean(phi^2)
  double phiMean = 0;   // mean(phi)
  double res = 0;       // relative residual of the state
  uint64_t iteration = 0;  // number of updates encoded when the stats were requested
};

class Solver {
 public:
  Solver(const wgpu::Device& device, Grid grid, const SolverParams& params = {});
  ~Solver();
  Solver(Solver&&) noexcept;
  Solver& operator=(Solver&&) noexcept;

  Grid grid() const;
  const SolverParams& params() const;

  // Changes parameters between updates (everything except nu, which is fixed at construction). Takes effect with
  // the next encodeStep; the design is kept.
  void setParams(const SolverParams& params);

  // Supports. Call before init(); changing them later needs a new init().
  void setScene(std::span<const Support> supports);

  // Load patch. May be called between updates at any time (e.g. while dragging): the next update continues from
  // the current design. With a load pad, the pad moves along and the design under its old position is restored.
  void setLoad(const Load& load);

  // Starts (or restarts) the optimization from the uniform design phi0: resets the state, solves it tightly once
  // for the reference compliance. Asynchronous: call update() regularly until ready() returns true.
  void init();
  void update();
  bool ready() const;

  // Records one update (state step + design step) into `encoder`. Needs ready(). Do not call setLoad/setParams
  // between two encodeStep calls on the same encoder: their uniform writes take effect immediately.
  void encodeStep(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);
  uint64_t iteration() const;  // updates encoded since init

  // Asks for fresh statistics (asynchronous, one request in flight at most). stats() returns the latest ones that
  // arrived; statsSerial() increases with every arrival.
  void requestStats();
  const Stats& stats() const;
  uint64_t statsSerial() const;

  // The design field: nx * ny * nz f32, x fastest, then y, then z (Storage | CopySrc | CopyDst). This is what
  // topopt::Renderer reads.
  const wgpu::Buffer& phi() const;

  // ---- for tests and tools
  double referenceCompliance() const;      // set by init
  const wgpu::Buffer& scalarSlots() const; // 4096 f32: dot products, objective pieces, f16 scales
  const wgpu::Buffer& displacement() const; // current nodal displacements (padded SoA planes, f32)
  uint64_t displacementFloats() const;
  int levels() const;
  // WGSL of every pipeline created so far (template name, expanded code)
  struct ShaderText { std::string name, code; };
  std::vector<ShaderText> shaderSources() const;
  // GPU memory held in buffers, bytes
  uint64_t bufferBytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

}  // namespace topopt
