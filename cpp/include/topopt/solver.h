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

#include <functional>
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
  // The same for the updates of the half-resolution grid that follow a move of the controls (the eight updates
  // after a move, see coarseOnMove); 0: gateEnergy. While the controls move, every update starts from a state that
  // the move has just disturbed, and the coarse grid's state step brings it back to gateEnergy within an update or
  // two. Design steps taken at that accuracy (1% of the energy is 10% of the strains) answer to the state's error
  // as much as to the move: with gateEnergy = 1e-2 single design steps of a drag change the material volume by 1 to
  // 2%, back and forth, and the thin members flicker. With a tighter gate there the design follows the drag
  // without that. In those updates the coarse grid takes up to four CG steps (instead of two) until the gate opens:
  // its state step is cheap, and the design then keeps following a drag in which the controls move with every
  // update. (Never looser than gateEnergy.)
  double gateOnMove = 0;
  double scaleMax = 1;
  double sdsTau = 0.15;      // step scale of the smoothed-gradient direction
  // Storage of the state solver's work vectors (search direction, preconditioned residual, coarse multigrid
  // vectors): true = scaled f16 pairs (half the memory traffic; what the standard scenes use), false = f32. Thin
  // prescribed plates under a distributed load (the footbridge) need f32: with f16 the Krylov iteration stalls.
  // Fixed at construction.
  bool f16Krylov = true;
  // Sparse updates. Most of the grid is void once a design has formed. A sparse update runs the fine-level kernels of
  // the state solver only on the tiles that touch the active set: the 4^3-cell bricks that hold material
  // (phi > sparsePhiTol) and sparseRings bricks around them. Outside it the displacement stays as it is. A dense
  // update, at least every sparsePeriod-th, moves the displacement of the void as well and measures how much of the
  // state's energy error sits there; the following updates are sparse only while that is below sparseVoidTol times
  // the gate's tolerance and at most sparseMaxActive of the tiles are active. The equations are those of the dense
  // update; what changes is how often the void's part of the displacement is refreshed.
  bool sparse = false;
  int sparseRings = 2;
  int sparsePeriod = 8;
  double sparseMaxActive = 0.6;
  double sparseVoidTol = 0.1;
  double sparseCalm = 0.25;  // sparse updates only while the state's energy error is below this times the gate's tolerance
  double sparsePhiTol = 1e-3;
  int sparseRebuild = 1;     // the active set is rebuilt after every sparseRebuild-th sparse update of a series
  // State step only every stateEvery-th update while the state is far more accurate than the design step needs: a
  // sparse update whose energy error (of the last state step) is below stateSkipTol times the gate's tolerance
  // leaves the state step out and only takes the design step, with the element energies of the unchanged
  // displacement in the new stiffness. At most stateEvery - 1 updates in a row do so. 1: every update has its state step.
  // (sparsePeriod counts the updates that take a state step.)
  int stateEvery = 1;
  double stateSkipTol = 0.05;
  // A sparse update takes one state step. When that leaves the gate closed, the next update is a dense one (with a
  // second state step if needed), and one more dense update follows before sparse updates resume. With
  // sparseStay > 0 a sparse update that left the gate closed by a factor of at most sparseStay is followed by another
  // sparse update instead (one more state step on the active tiles, no design step in between); after two such
  // updates in a row the dense one comes.
  double sparseStay = 0;
  // The active set is rebuilt after every sparseRebuild-th sparse update. With sparseRebuildRatio > 0 also when a
  // sparse state step finds its search direction far stiffer than its residual says (p.Kp > sparseRebuildRatio * r.z;
  // 2 to 8 is normal): the design has then moved close to the edge of the active set, where the nodes are held, and
  // the multigrid correction overshoots there, so that r.z over-estimates the state's error (by a factor of up to
  // 200) and closes the gate. Such a reading also counts as mild for sparseStay.
  double sparseRebuildRatio = 0;
  // A sparse state step solves on the active nodes with all others held, but its multigrid correction comes from
  // coarse levels that know nothing of the held nodes. With sparseCoarseMasks = n the coarse levels 1 .. n hold
  // their nodes outside the active set as well in sparse updates (a node of level l is active when the fine node it
  // lies on is). Dense updates are as before.
  int sparseCoarseMasks = 0;
  // In sparse updates the design step runs on the tiles of the active set, so the smoothing of the gradient is needed
  // there only: its passes after the first leave out the workgroups that have no active tile within their reach (1
  // to 11 cells, by pass). The same values reach the design step; no result changes.
  bool sparseBlurMask = true;
  // Coarse-to-fine start: the first coarseStart updates after init() run on a grid of half the resolution (an eighth
  // of the cells, so they cost about a sixth); phi() shows that design, every coarse cell as eight cells. Then the
  // design and the displacement are interpolated to this grid and the updates continue here. 0: off. Needs grid
  // sizes divisible by 8 (by 32 in x with prescribed regions); otherwise the start is the ordinary one.
  int coarseStart = 0;
  // Of those, the first coarseStart2 run on a grid of a quarter of the resolution (the half-resolution grid's own
  // coarse-to-fine start; needs sizes divisible by 16, by 64 in x with prescribed regions).
  int coarseStart2 = 0;
  // Coarse grid on a move of the controls. A setLoad / setPrimitives while the full grid runs hands the current
  // design (averaged over 2x2x2 cells) and displacement to the half-resolution grid, which runs the updates until
  // coarseOnMove updates have passed without a further move; then the full grid takes over as after the opening.
  // phi() shows the coarse design meanwhile. 0: off. Needs the same grid sizes as coarseStart. A setPrimitives that
  // changes void regions only stays on the full grid (and ends a coarse phase that an earlier move started) when
  // voidMovesOnFullGrid is set.
  int coarseOnMove = 0;
  bool voidMovesOnFullGrid = false;
  // On the coarse grid the void kept above a ribbon reaches at least this many (coarse) cells beyond the ribbon's
  // edges (0: as on this grid, relative to the ribbon's width). A strip of fewer than four cells does not keep
  // material from growing up beside the ribbon: at 256x128x128 the footbridge grows an arch beside its deck when the
  // clearance box is pushed under it, which the 512x256x256 grid (strip of three of its cells) does not.
  double coarseVoidStrip = 0;
  // While a coarse grid runs, every update is followed by a pass that writes its design into phi() (each coarse cell
  // as eight cells). deferShow leaves that pass to encodeShow(), which a host calls once before it draws: several
  // coarse updates per frame then cost one such pass.
  // Adaptive length of the coarse phases (0: off, they last coarseStart / coarseOnMove updates). With coarseAdaptTol
  // a coarse phase ends as soon as the coarse grid's objective has changed by less than this fraction over 20 of its
  // updates (with an open gate at both ends), but not before coarseAdaptMinStart updates of the opening or
  // coarseAdaptMinMove updates after the last move of the controls; coarseStart and coarseOnMove are then the longest
  // such phases. The objective is read back every 20 coarse updates; see pendingDecision().
  double coarseAdaptTol = 0;
  int coarseAdaptMinStart = 100, coarseAdaptMinMove = 60;
  bool deferShow = false;
  // What phi() holds while a coarse grid runs: every coarse cell as its eight cells (false), or the coarse design
  // interpolated trilinearly between the coarse cell centres (true: the same field without the steps of the cells;
  // nothing is sharpened or otherwise changed).
  bool coarseShowLinear = false;
  // Kernels that the solver itself switches on and off on the GPU (design passes behind the energy gate, the second
  // state step, the dense and the sparse variants) or whose size it sets there (lists of active tiles) are dispatched
  // directly at their full size, and the workgroups beyond the size that the control kernels set return at once.
  // Same work in the same workgroups as with indirect dispatches (false), which cost a WebGPU implementation a
  // validation pass each: with Dawn about 0.4 ms of CPU time per dispatch, and there are up to 190 per update.
  bool guardedDispatch = true;
  // How the full grid's start design is made from the coarse one at a takeover: 0 trilinear interpolation, 1 the
  // same with every interface narrowed to this grid's width at its place, 2 narrowed so that the integral of phi^2
  // across it (the material and stiffness of the member) is kept. See shaders/solver/upphi.wgsl.
  int takeoverSharpen = 0;
  // At a takeover the interpolated displacement is scaled along itself to its energy minimum on the full grid.
  bool takeoverScale = false;
};

// A prescribed region of the design, in domain units (height 1). Solid regions are held at phi = 1, void regions at
// phi = 0; later primitives in the list win over earlier ones, ribbons take the role of the nearest segment.
struct Primitive {
  enum class Kind : uint32_t { Box = 1, Ribbon = 2, Capsule = 3, Sphere = 4 };
  enum class Role : uint32_t { Free = 0, Solid = 1, Void = 2 };
  Kind kind = Kind::Box;
  Role role = Role::Solid;
  std::array<double, 3> a{}, b{};  // box: min and max corner; ribbon and capsule: the two ends; sphere: centre a
  double r = 0;                    // ribbon: half width; capsule, sphere: radius
  double t = 0;                    // ribbon: thickness, downwards from its top surface
  uint32_t flags = 0;              // kLoaded: the ribbon's top surface carries the distributed load
  double headroom = 0;             // ribbon: height of the space above it that is kept void ...
  double headroomWidthFrac = 0;    // ... and its width relative to the ribbon's
  static constexpr uint32_t kLoaded = 1;
};
struct RegionOptions {
  bool ribbonLoad = true;  // the load is a total downward force spread over the top nodes of the loaded ribbons
  double totalF = 1;       // (replaces the patch load of setLoad); false: regions only, the patch load stays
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
  // sparse updates (SolverParams::sparse): share of the fine-level tiles in the active set, how many updates ran
  // sparse and dense so far, and the part of the energy error outside the active set at the last dense update,
  // relative to the gate's tolerance
  double activeFraction = 1;
  uint64_t sparseUpdates = 0, denseUpdates = 0;
  double voidError = 0;
  bool coarse = false;  // the statistics are those of the half-resolution grid of a coarse-to-fine start
};

class Solver {
 public:
  Solver(const wgpu::Device& device, Grid grid, const SolverParams& params = {});
  ~Solver();
  Solver(Solver&&) noexcept;
  Solver& operator=(Solver&&) noexcept;

  Grid grid() const;
  const SolverParams& params() const;

  // Changes parameters between updates (everything except nu, e0 and f16Krylov, which are fixed at construction).
  // Takes effect with the next encodeStep; the design is kept.
  void setParams(const SolverParams& params);

  // Supports. Call before init(); changing them later needs a new init().
  void setScene(std::span<const Support> supports);

  // Load patch. May be called between updates at any time (e.g. while dragging): the next update continues from
  // the current design. With a load pad, the pad moves along and the design under its old position is restored.
  // Ends a ribbon load set by setPrimitives.
  void setLoad(const Load& load);

  // Prescribed regions (at most kMaxPrimitives) and, with options.ribbonLoad, the distributed load on the loaded
  // ribbons. May be called between updates at any time (dragging): the regions are re-evaluated on the GPU at the
  // start of the next update, and the design that a region covered before is restored where it moved away.
  // Needs nx to be a multiple of 16. clearRegions() goes back to no regions (and to the patch load of setLoad).
  static constexpr size_t kMaxPrimitives = 64;
  void setPrimitives(std::span<const Primitive> primitives, const RegionOptions& options = {});
  void clearRegions();

  // Starts (or restarts) the optimization from the uniform design phi0: resets the state, solves it tightly once
  // for the reference compliance. Asynchronous: call update() regularly until ready() returns true.
  void init();
  void update();
  bool ready() const;

  // Records one update (state step + design step) into `encoder`. Needs ready(). Do not call setLoad/setParams
  // between two encodeStep calls on the same encoder: their uniform writes take effect immediately.
  void encodeStep(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);
  uint64_t iteration() const;  // updates encoded since init
  // true while the updates run on a coarser grid (coarseStart, coarseOnMove): stats() and phi() are that grid's then
  bool onCoarseGrid() const;
  // coarseAdaptTol: true while a readback that may end the coarse phase is in flight (update() takes it once it has
  // arrived). A host that needs reproducible sessions waits for it before it encodes the next update:
  //   while (solver.pendingDecision()) { <wait for the GPU, process events>; solver.update(); }
  // Other hosts just call update() once per frame; the phase then ends a few updates later.
  bool pendingDecision() const;
  // the solver whose grid is running: this one, or (recursively) its coarse grid's. For tools that read that grid's
  // scalar slots and reference compliance directly.
  const Solver& activeSolver() const;
  // Records what a moved load pad or changed regions need (one pass named "ctrl") if anything is pending. encodeStep
  // does this by itself; call it separately only to time it apart from the update.
  void encodeControls(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);
  // With SolverParams::deferShow: brings phi() up to date while a coarse grid runs (a pass named "show"; nothing
  // otherwise). Call it after the frame's encodeStep calls, before anything reads phi().
  void encodeShow(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);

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
  // One update like encodeStep, but with every kernel in a compute pass of its own, so that each can be timed:
  // ts(i) supplies the timestamp writes of kernel i of the returned list. boundBytes is the total size of the buffers
  // the kernel binds (an upper bound of what it reads and writes); gated kernels are dispatched through the table of sizes that the
  // control kernels write and do nothing in updates where their group is switched off.
  struct KernelSpan { std::string phase, kernel; uint64_t boundBytes = 0; bool gated = false; };
  std::vector<KernelSpan> encodeStepPerKernel(const wgpu::CommandEncoder& encoder,
                                              const std::function<const wgpu::PassTimestampWrites*(size_t)>& ts = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

}  // namespace topopt
