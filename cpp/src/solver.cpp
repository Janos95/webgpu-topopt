// Solver: host side. The kernels are cpp/shaders/solver/*.wgsl.
//
// State solver: f32 Q1 elasticity in Walsh-Hadamard modal form, geometric multigrid V-cycle (block-Jacobi / Chebyshev
// smoothing, rediscretized coarse levels from pooled element stiffness, Cholesky on the coarsest level), one
// preconditioned CG step per update with the search direction carried across updates, and a second step when the
// energy gate is closed. Work vectors are Z-paired f16 with power-of-2 scales that live in the scalar slots.
// Design step: gradient + wide separable smoothing (the SDS direction), a factored line search over four trial steps,
// a Jacobi relaxation of the phase-field terms, and the interpolation of the new element stiffness, fused with its
// first pooling. The design passes are switched by a table of dispatch sizes that control kernels write, so the GPU
// itself skips them while the gate is closed (see guardedOp).
//
// This is a port of the JavaScript solver that the project started with (src/topopt3d_fast.js, last present in commit
// 7a7f529): buffers, uniform words, bind slots and dispatch sizes follow it one to one, and the two gave bit-identical
// fields on the same Dawn (cpp/tools/migration/solver_compare.mjs). cpp/tests/check.sh keeps those results fixed.
#include "topopt/solver.h"

#include "gpu_util.h"
#include "jsnum.h"
#include "wgsl.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace topopt {

namespace {

using jsnum::pow2Floor;
using jsnum::toPrecision;

// scalar slots (f32) in S
constexpr uint32_t SL_STATE = 0, SL_TIGHT = 64, SL_SCALE = 126, SL_FF = 127, SL_STATS = 128, SL_MM = 256, SL_NSLOTS = 4096;
constexpr uint32_t SL_DOBJ_DIRTY = 160, SL_SC_R_CUR = 168;  // SC_R_CUR: first of the seven f16 scale slots
// groups of the indirect dispatch table (what the control kernels switch on and off)
constexpr uint32_t IND_DESIGN = 0, IND_DOBJ = 1, IND_STATE2 = 2;
// sparse stepping: the first state step on the whole grid / on the active tiles, and the copy after a dense step
constexpr uint32_t IND_DENSE = 3, IND_SPARSE = 4, IND_SYNC = 5;
constexpr uint32_t IND_STEP_DENSE = 7, IND_STEP_SPARSE = 8;  // line search and design step on the whole grid / the active tiles
constexpr uint32_t IND_ACT = 9;  // the rebuild of the active set after a design step
constexpr uint64_t MOVE_GATE_UPDATES = 8;  // SolverParams::gateOnMove holds for this many coarse updates after a move
// the coarse levels' stiffness and the coarsest factorization in the sparse solver: at the start of the first update
// with a state step after a design step (shaders/solver/spmode.wgsl), not after every design step
constexpr uint32_t IND_HIER = 12;
// a third and a fourth state step of an update of the coarse grid right after a move of the controls (gateOnMove)
constexpr uint32_t IND_STATE3 = 13, IND_STATE4 = 14;
// the smoothing passes after the first: their axes, and how far (in cells) from the active design tiles the design
// step depends on their output (shaders/solver/blurmask.wgsl)
constexpr int BLUR_AXIS[5] = {1, 2, 0, 1, 2};
constexpr uint32_t BLUR_MARGIN[5][3] = {{6, 6, 11}, {6, 6, 6}, {1, 6, 6}, {1, 1, 6}, {1, 1, 1}};
constexpr uint32_t GRAD_MARGIN[3] = {6, 11, 11};  // the same for the gradient pass with its smoothing along x
// the parts of the first state step that both grids' variants share (off in an update that skips the state step), and
// what such an update runs instead
constexpr uint32_t IND_STATE1 = 10, IND_SKIP = 11;
constexpr uint32_t SL_ZERO = 700;  // a slot that nothing writes
constexpr uint32_t SL_SP_MODE = 200, SL_SP_END = 217;  // slots of shaders/solver/spmode.wgsl
constexpr uint32_t SL_TAKEOVER = 680;  // 4 slots: f.v, f.v - v.K v, |r|^2 of the interpolated displacement at a takeover
constexpr size_t MV_WORD = 9, NPARTS_WORD = 19;  // words of the design uniform block that some kernels reuse
constexpr uint32_t MAX_PARTS = 1024, MAX_IND_SLOTS = 256;
constexpr uint64_t ADAPT_WINDOW = 20;  // coarse updates between two samples of the coarse objective (coarseAdaptTol)
constexpr uint64_t IND_STRIDE = 256;  // bytes between the entries of the dispatch table (each is also bound as a uniform block)
constexpr int CHEB_DEG0 = 1, CHEB_DEGC = 2;  // smoothing sweeps on level 0 / on the coarse levels
const double SIGMA = 1.4142135623730951 / 6;  // Modica-Mortola surface tension of the double well

struct Word {
  enum Type { U, F, I } type;
  double value;
};
Word U(double v) { return {Word::U, v}; }
Word F(double v) { return {Word::F, v}; }
Word I(double v) { return {Word::I, v}; }
using Words = std::vector<Word>;
using Binds = std::vector<std::pair<uint32_t, gpu::Res>>;

struct Op {
  wgpu::ComputePipeline pipeline;
  wgpu::BindGroup bindGroup;
  uint32_t wx = 1, wy = 1, wz = 1;
  wgpu::Buffer indirect;  // set: dispatch indirectly from this buffer at indirectOffset
  uint64_t indirectOffset = 0;
  bool guarded = false;   // dispatched at full size; workgroups beyond the size in the dispatch table return at once
  wgpu::Buffer ub;        // its uniform block and resources (what a guarded variant of it binds again)
  Binds binds;
  std::string name;    // kernel variant and level (for profiling)
  uint64_t bytes = 0;  // total size of the buffers it binds
};
using Ops = std::vector<Op>;
struct Phase { const char* name; Ops ops; };

struct Level {
  uint32_t l = 0, nex = 0, ney = 0, nez = 0, nnx = 0, nny = 0, nnz = 0;
  uint64_t nn = 0, ndof = 0, ne = 0, neP = 0;
  uint32_t stride = 0;  // x-stride of the padded nodal planes (multiple of 16)
  uint64_t nPlane = 0, nVec = 0;
  uint32_t nnzP = 0;    // z-layers of a Z-paired vector
  uint64_t nPlaneP = 0, nVecP = 0;
  uint32_t maskStride = 0;
  uint64_t maskWords = 0;
  uint32_t bz = 4, bzC = 4;  // z-depth of the kernels' tiles on this level / of the restriction to the next
  double eScale = 1, bScaleMul = 1;
  bool f16E = false, f16B = false, f16X = false;
  wgpu::Buffer MASK, E, b, xA, xB;
};

struct Box { uint32_t x0, x1, y0, y1, z0, z1; };

uint32_t ceilDiv(uint64_t a, uint64_t b) { return uint32_t((a + b - 1) / b); }

// 24x24 stiffness of a unit cube (E = 1), 2x2x2 Gauss; local node a = (a&1, a>>1&1, a>>2)
std::vector<double> computeK0(double nu) {
  const double lam = nu / ((1 + nu) * (1 - 2 * nu)), mu = 1 / (2 * (1 + nu));
  double D[6][6] = {};
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) D[i][j] = i == j ? lam + 2 * mu : lam;
  for (int i = 3; i < 6; i++) D[i][i] = mu;
  const double g[2] = {-1 / std::sqrt(3.0), 1 / std::sqrt(3.0)};
  std::vector<double> K(576, 0.0);
  for (double gx : g) for (double gy : g) for (double gz : g) {
    double B[6][24] = {};
    for (int a = 0; a < 8; a++) {
      const double sx = (a & 1) ? 1 : -1, sy = (a >> 1 & 1) ? 1 : -1, sz = (a >> 2) ? 1 : -1;
      const double dx = 0.25 * sx * (1 + sy * gy) * (1 + sz * gz), dy = 0.25 * sy * (1 + sx * gx) * (1 + sz * gz),
                   dz = 0.25 * sz * (1 + sx * gx) * (1 + sy * gy);
      B[0][3 * a] = dx; B[1][3 * a + 1] = dy; B[2][3 * a + 2] = dz;
      B[3][3 * a] = dy; B[3][3 * a + 1] = dx;
      B[4][3 * a + 1] = dz; B[4][3 * a + 2] = dy;
      B[5][3 * a] = dz; B[5][3 * a + 2] = dx;
    }
    for (int i = 0; i < 24; i++) for (int j = 0; j < 24; j++) {
      double s = 0;
      for (int p = 0; p < 6; p++) for (int q = 0; q < 6; q++) s += B[p][i] * D[p][q] * B[q][j];
      K[size_t(i * 24 + j)] += s / 8;  // detJ = 1/8, unit weights
    }
  }
  return K;
}

// Upper bound on lambda_max(blockdiag_3x3(K0)^-1 K0): 40 steps of power iteration on the 24x24 cube matrix
double elementBlockLmax(const std::vector<double>& K0) {
  double Binv[8][9];
  for (int a = 0; a < 8; a++) {
    const int o = 3 * a;
    const double A = K0[size_t(o * 24 + o)], B = K0[size_t(o * 24 + o + 1)], C = K0[size_t(o * 24 + o + 2)];
    const double D = K0[size_t((o + 1) * 24 + o + 1)], E = K0[size_t((o + 1) * 24 + o + 2)], Fz = K0[size_t((o + 2) * 24 + o + 2)];
    const double c00 = D * Fz - E * E, c01 = C * E - B * Fz, c02 = B * E - C * D;
    const double det = A * c00 + B * c01 + C * c02;
    const double c11 = A * Fz - C * C, c12 = B * C - A * E, c22 = A * D - B * B;
    const double m[9] = {c00 / det, c01 / det, c02 / det, c01 / det, c11 / det, c12 / det, c02 / det, c12 / det, c22 / det};
    std::copy(m, m + 9, Binv[a]);
  }
  double v[24];
  for (int i = 0; i < 24; i++) v[i] = std::sin(1.7 * i + 0.3);
  double lam = 3.16;
  for (int it = 0; it < 40; it++) {
    double kv[24], w[24];
    for (int i = 0; i < 24; i++) {
      double s = 0;
      for (int j = 0; j < 24; j++) s += K0[size_t(i * 24 + j)] * v[j];
      kv[i] = s;
    }
    for (int a = 0; a < 8; a++) {
      const double* m = Binv[a];
      const int o = 3 * a;
      const double x = kv[o], y = kv[o + 1], z = kv[o + 2];
      w[o] = m[0] * x + m[1] * y + m[2] * z;
      w[o + 1] = m[3] * x + m[4] * y + m[5] * z;
      w[o + 2] = m[6] * x + m[7] * y + m[8] * z;
    }
    double nrm = 0;
    for (int i = 0; i < 24; i++) nrm += w[i] * w[i];
    nrm = std::sqrt(nrm);
    lam = nrm;
    for (int i = 0; i < 24; i++) v[i] = w[i] / nrm;
  }
  return lam;
}

// asynchronous readback of a small buffer range
struct Readback {
  struct Shared { bool pending = false, done = false, ok = false; };
  wgpu::Buffer rb;
  uint64_t bytes = 0;
  std::shared_ptr<Shared> st = std::make_shared<Shared>();

  bool pending() const { return st->pending; }
  // copies src[0, bytes) (after everything submitted so far) and maps the copy
  void request(const wgpu::Device& device, const wgpu::Buffer& src, uint64_t nbytes) {
    if (!rb || bytes != nbytes) {
      rb = gpu::buffer(device, nbytes, wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst, "topopt.readback");
      bytes = nbytes;
    }
    wgpu::CommandEncoder enc = device.CreateCommandEncoder();
    enc.CopyBufferToBuffer(src, 0, rb, 0, nbytes);
    wgpu::CommandBuffer cb = enc.Finish();
    device.GetQueue().Submit(1, &cb);
    st->pending = true; st->done = false; st->ok = false;
    std::shared_ptr<Shared> s = st;
    rb.MapAsync(wgpu::MapMode::Read, 0, nbytes, wgpu::CallbackMode::AllowSpontaneous,
                [s](wgpu::MapAsyncStatus status, wgpu::StringView) { s->done = true; s->ok = status == wgpu::MapAsyncStatus::Success; });
  }
  // true once: the data has arrived (out is filled) or the readback failed (out is empty)
  bool take(std::vector<float>& out) {
    if (!st->pending || !st->done) return false;
    st->pending = false;
    out.clear();
    if (st->ok) {
      const float* p = static_cast<const float*>(rb.GetConstMappedRange(0, bytes));
      if (p) out.assign(p, p + bytes / 4);
      rb.Unmap();
    }
    return true;
  }
};

// options of the op builders below
struct MatOpts { bool f16X = false; wgpu::Buffer zTmpOut; double omega0 = 0; bool sparse = false; };
struct JacOpts { wgpu::Buffer xc; bool doDotRZ = false; int sRZ = -1, sRR = -1; bool sparse = false, noReduce = false; };
struct VcOpts { bool doDotRZ = false; int sRZ = -1, sRR = -1; bool skipL0Jac0 = false; wgpu::Buffer firstSweep; };
struct CgMeta { uint32_t sPrevOpen = 0, sPrevRZ = 0, sPR = 0; };
using Flags = std::vector<std::pair<const char*, std::string>>;
const char* b01(bool v) { return v ? "1" : "0"; }

}  // namespace

struct Solver::Impl {
  wgpu::Device device;
  wgpu::Queue queue;
  Grid g;
  SolverParams o;
  uint64_t N = 0;
  std::vector<Level> levels;
  double aeScale = 1, lmaxElem = 0, w1 = 0;
  double preW2[2] = {0, 0}, postW2[2] = {0, 0};
  std::vector<double> K0host;

  // buffers
  uint64_t allocated = 0;
  wgpu::Buffer vBufs[2], r, z, pBufs[2], f, loadU, padU, padMoveU, padSave, E, K0, Ltri;
  wgpu::Buffer phi, AE, dX, dY, phiR, PART, PART_BIG, indBuf, indTable, indAlways, S;
  uint64_t padSaveCap = 0;
  int vIdx = 0;

  // scene, load, pad
  std::vector<uint8_t> freeBits;  // per node of level 0: bit d set = direction d is free
  bool haveScene = false, haveLoad = false;
  Load load;
  double lastFy = 0, fNorm = 0;
  struct Patch { uint32_t ix0, ix1, iy, iz0, iz1; };
  std::optional<Patch> patch;
  std::optional<Box> padBox, padPrev;
  // the sparse solver was switched off (setParams) while its coarse levels may still wait for their update
  bool hierPending = false;
  bool padMovePending = false;

  // prescribed regions and the distributed ribbon load
  bool useRegions = false, useRibbonLoad = false, regionsPending = false;
  wgpu::Buffer regMask, phiSave, regU;  // 2 bits per cell (0 free, 1 solid, 2 void); the design under the regions; primitives
  wgpu::Texture loadTex;                // per (x, z) node column: 1 + y index of the loaded node, 0 = none
  wgpu::TextureView loadTexView;
  std::vector<Primitive> lastPrims;
  double lastTotalF = 1;

  // sparse stepping: activity bricks (4^3 cells, one bit each), the mask of the active nodes, and per kernel tiling
  // the list of tiles that touch an active brick
  struct Tiling {
    uint32_t ntx = 0, nty = 0, ntz = 0, slot = 0;
    wgpu::Buffer flags, U;
    wgpu::Texture listTex;
    wgpu::TextureView list;
    uint32_t count() const { return ntx * nty * ntz; }
  };
  bool sparseReady = false, activityDirty = false;
  // sparseBlurMask: for the smoothing passes 2 .. 6, one word per workgroup of the pass (1: no active design tile
  // within the pass's margin, see blurmask.wgsl) and the uniform of the kernel that fills it
  wgpu::Buffer blurSkip[5], blurSkipU[5];
  // the same for the gradient pass (which is also the first smoothing pass), and the sums of its workgroups: these
  // must outlive the update, since a workgroup that is left out keeps its sums (shaders/solver/gradbx.wgsl)
  wgpu::Buffer gradSkip, gradSkipU, PART_GRAD;
  wgpu::Buffer brickU, Mb, Db, DUb, Dlast, MASKS, COUNTS, PART_STATS;
  // sparseCoarseMasks: the active-node masks of the coarse levels 1 .. n (index = level) and their small uniforms;
  // buildActive: the ops being built bind them instead of the levels' own masks
  std::vector<wgpu::Buffer> actMask, actMaskU;
  bool buildActive = false;
  const wgpu::Buffer& maskOf(uint32_t l) const { return buildActive && l < actMask.size() && actMask[l] ? actMask[l] : levels[l].MASK; }
  uint32_t nbx = 0, nby = 0, nbz = 0, wpr = 0;
  uint64_t partBigEntries = 0;
  Tiling tNode, tElem, tElemU, tCoarse, tDesign;
  // level 1 of the sparse state step (with sparseCoarseMasks its nodes outside the active set are held): the tiles of
  // its smoother and of its residual + restriction, with a state per tile: 1 it has an active node; 0 it has none and
  // the level's buffers hold zeros there (which is what the kernels would write), so its workgroups are left out
  // (bjac.wgsl, LSKIP); 2 it has none but the buffers hold other values. A dense state step turns every 0 into 2, a
  // rebuild of the active set makes a tile that is no longer active 2, and a sparse state step, which runs the
  // tiles in state 2 once more, turns every 2 into 0.
  Tiling tL1, tL1R, tL1J;  // (block-Jacobi sweeps, residual + restriction, first sweep: each kernel has its own tiles)
  Op opTileMark(const Tiling& t, uint32_t from, uint32_t to) {
    return opThreads("tilemark", 0, {}, {U(t.count()), U(from), U(to), U(0)}, {{1, t.flags}}, t.count());
  }

  // coarse-to-fine start: a solver of half the resolution runs the opening; see startCoarse()
  std::unique_ptr<Solver> coarse;
  bool coarsePhase = false;
  uint64_t coarseIter = 0, coarseDone = 0, coarseTarget = 0;
  bool detour = false, adoptPending = false;  // the coarse grid runs after a move of the controls / is about to
  // gateOnMove: updates of the coarse grid since the last move of the controls (those right after a move wait for
  // the tighter gate), and on the coarse solver itself, whether its next update has that gate
  uint64_t coarseSinceMove = MOVE_GATE_UPDATES;
  bool tightGate = false;
  bool showPending = false;                   // deferShow: phi() does not show the coarse grid's latest update yet
  // coarseAdaptTol: the end of a coarse phase is decided from the coarse grid's objective, read back every
  // ADAPT_WINDOW coarse updates. adaptEpoch changes whenever earlier samples stop being comparable (a new phase, a
  // move of the controls).
  Readback adaptRb;
  uint64_t adaptEpoch = 0, adaptEpochAt = 0, adaptIterAt = 0, adaptPrevIter = 0;
  bool adaptHavePrev = false;
  int adaptCalm = 0;  // consecutive windows over which the objective stood still
  double adaptPrevJ = 0;
  void adaptReset() { adaptEpoch++; adaptHavePrev = false; adaptCalm = 0; }
  std::vector<Support> sceneSupports;
  wgpu::Buffer regUInit, downPadU;

  // pipelines, ops, programs
  std::unordered_map<std::string, wgpu::ComputePipeline> pipes;  // by expanded source
  std::vector<Solver::ShaderText> sources;
  std::set<std::string> verified;  // kernel variants of shaders/solver/variants.txt
  std::unordered_map<std::string, Op> ops;
  std::unordered_map<std::string, Op> guardOps;
  struct Program { Ops state, stats, design, hier; };
  std::map<int, Program> progs;  // update program by parity of the displacement ping-pong
  std::string indTableKey;

  // run state
  double Cref = 0;
  bool haveCref = false;
  uint64_t iter = 0;
  enum class InitPhase { Idle, Tight, Audit, Ready } phase = InitPhase::Idle;
  bool reinit = false, tightFirst = false;
  int tightIt = 0;
  Ops tightBatch;
  Readback slotsRb, statsRb;
  Stats stats;
  uint64_t statsSerial = 0, statsIter = 0;

  // ---------------------------------------------------------------- infrastructure
  wgpu::Buffer buf(uint64_t bytes, wgpu::BufferUsage extra = wgpu::BufferUsage::None, const char* label = "topopt.solver") {
    const uint64_t size = std::max<uint64_t>(16, (bytes + 15) / 16 * 16);
    allocated += size;
    return gpu::buffer(device, size, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::CopyDst | extra, label);
  }
  wgpu::Buffer uniform(uint64_t bytes) { return gpu::buffer(device, bytes, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "topopt.solver.uniform"); }
  void writeFloats(const wgpu::Buffer& b, uint64_t slot, std::initializer_list<float> v) { queue.WriteBuffer(b, slot * 4, v.begin(), v.size() * 4); }

  bool K() const { return o.f16Krylov; }  // work vectors of the state solver are f16 pairs with dynamic scales
  bool useLoadPad() const { return o.loadPad > 0; }
  double gScale() const {
    const double nun = o.volPenalty / double(N);
    const double gamn = o.gamma / (SIGMA * g.ny * g.ny);
    return pow2Floor(16.0 / std::max({2.0 * nun, gamn, 1e-20}));
  }
  double dScale() const { return pow2Floor(256.0 / std::max(o.sdsTau, 1e-6)); }

  // numeric template parameters of a kernel that runs on level l (see cpp/shaders/solver/*.wgsl)
  wgsl::Defines defines(uint32_t l) const {
    wgsl::Defines d;
    auto level = [&](const Level& lv, const std::string& sfx) {
      d.set("BZ" + sfx + "_U", std::to_string(lv.bz) + "u").set("BZ" + sfx, std::to_string(lv.bz));
      d.set("BZC" + sfx + "_U", std::to_string(lv.bzC) + "u").set("BZC" + sfx, std::to_string(lv.bzC));
      d.set("E_INV_SCALE" + sfx, toPrecision(1 / lv.eScale)).set("E_SCALE" + sfx, toPrecision(lv.eScale));
      d.set("B_SCALE_MUL" + sfx, toPrecision(lv.bScaleMul));
    };
    level(levels[l], "");
    if (l + 1 < levels.size()) level(levels[l + 1], "_COARSE");
    if (l > 0) level(levels[l - 1], "_FINE");
    const uint32_t bzd = std::min(levels[0].bz, 16u);
    d.set("BZ_DESIGN_U", std::to_string(bzd) + "u").set("BZ_DESIGN", std::to_string(bzd));
    d.set("AE_SCALE", toPrecision(aeScale)).set("AE_INV_SCALE", toPrecision(1 / aeScale));
    d.set("SHARP_K", o.takeoverSharpen == 2 ? "2.718281828" : "1.0");
    d.set("G_SCALE", toPrecision(gScale())).set("G_INV_SCALE", toPrecision(1 / gScale()));
    d.set("D_SCALE", toPrecision(dScale())).set("D_INV_SCALE", toPrecision(1 / dScale()));
    // elasticity constants of the modal element matrix
    const double nu = o.nu, lam = nu / ((1 + nu) * (1 - 2 * nu)), mu = 1 / (2 * (1 + nu));
    d.set("K_LAM16", toPrecision(lam / 16)).set("K_2MU16", toPrecision((2 * mu) / 16)).set("K_MU16", toPrecision(mu / 16));
    d.set("K_B1", toPrecision((lam + 3 * mu) / 48)).set("K_B2", toPrecision(lam / 48)).set("K_S2", toPrecision(mu / 48));
    d.set("K_XYZ", toPrecision((lam + 4 * mu) / 144)).set("D0_BLK", toPrecision((lam + 4 * mu) / 9)).set("C0_BLK", toPrecision((lam + mu) / 12));
    return d;
  }

  void loadVerifiedVariants() {
    const std::string_view text = wgsl::raw("solver/variants.txt");
    for (size_t pos = 0; pos < text.size();) {
      size_t e = text.find('\n', pos);
      if (e == std::string_view::npos) e = text.size();
      const std::string_view ln = text.substr(pos, e - pos);
      pos = e + 1;
      if (!ln.empty() && ln[0] != '#') verified.emplace(ln);
    }
  }

  // The kernel `family` (shaders/solver/<family>.wgsl) specialized by `flags` for level `level`. Only variants that
  // were checked against the reference implementation are accepted (shaders/solver/variants.txt).
  wgpu::ComputePipeline pipe(const std::string& family, uint32_t level, Flags flags = {}) {
    std::sort(flags.begin(), flags.end(), [](const auto& a, const auto& b) { return std::strcmp(a.first, b.first) < 0; });
    std::string variant = family;
    wgsl::Defines d = defines(level);
    for (const auto& [k, v] : flags) { variant += std::string(" ") + k + "=" + v; d.set(k, v); }
    if (!verified.count(variant)) throw std::logic_error("topopt::Solver: kernel variant '" + variant + "' is not in shaders/solver/variants.txt");
    const std::string code = wgsl::source("solver/" + family + ".wgsl", d);
    auto it = pipes.find(code);
    if (it != pipes.end()) return it->second;
    // (with guardedDispatch every kernel carries the guard, see below; `sources` lists the verified texts)
    wgpu::ComputePipeline p = gpu::computePipeline(device, o.guardedDispatch ? guardSource(code) : code, family.c_str());
    sources.push_back({variant, code});
    pipes.emplace(code, p);
    return p;
  }

  // ---- guarded dispatch (SolverParams::guardedDispatch)
  // A kernel that the control kernels switch on and off, or whose size they set, is dispatched directly at its full
  // size, and every workgroup outside the size in the dispatch table returns at once: the same workgroups do the same
  // work as with dispatchWorkgroupsIndirect from that table. (An indirect dispatch costs a browser a validation pass
  // with a buffer and a bind group of its own, about 0.4 ms of CPU time on this stack; with 190 of them per update the
  // GPU waited for the CPU most of the time.) The guard is added to the verified kernel text mechanically: an entry
  // of the table as a uniform block at binding 15, the test as the first statement of main, and num_workgroups
  // limited by the entry (which gives what that builtin gives under an indirect dispatch). Every kernel gets it, so
  // that a kernel has one pipeline; ops that nothing switches bind an entry larger than any dispatch (indAlways).
  static std::string guardSource(const std::string& code) {
    const size_t m = code.find("fn main(");
    const size_t brace = m == std::string::npos ? m : code.find('{', m);
    const size_t at = code.rfind("@compute", m);
    if (m == std::string::npos || brace == std::string::npos || at == std::string::npos) throw std::logic_error("topopt::Solver: kernel without a main to guard");
    std::string params = code.substr(m + 8, brace - (m + 8));  // "a: T, b: T) "
    auto nameAfter = [&](const std::string& attr) {
      const size_t a = params.find(attr);
      if (a == std::string::npos) return std::string();
      size_t b = a + attr.size();
      while (b < params.size() && params[b] == ' ') b++;
      size_t e = b;
      while (e < params.size() && (std::isalnum(static_cast<unsigned char>(params[e])) || params[e] == '_')) e++;
      return params.substr(b, e - b);
    };
    std::string wid = nameAfter("@builtin(workgroup_id)");
    const std::string nw = nameAfter("@builtin(num_workgroups)");
    std::string body = "\n  if (any(";
    if (!nw.empty()) {
      const size_t a = params.find("@builtin(num_workgroups)") + 24;
      const size_t b = params.find(nw, a);
      params.replace(b, nw.size(), "guard_nw_");
    }
    if (wid.empty()) {
      wid = "guard_wid_";
      const bool none = params.find(':') == std::string::npos;
      params = std::string("@builtin(workgroup_id) guard_wid_: vec3u") + (none ? "" : ", ") + params;
    }
    body += wid + " >= GUARD_.n)) { return; }";
    if (!nw.empty()) body += "\n  let " + nw + " = min(guard_nw_, GUARD_.n);";
    return code.substr(0, at) + "struct GuardU_ { n: vec3u, pad: u32 };\n@group(0) @binding(15) var<uniform> GUARD_: GuardU_;\n" + code.substr(at, m + 8 - at) + params +
           "{" + body + code.substr(brace + 1);
  }
  // `op` on entry `slot` of the dispatch table
  Op guardedOp(const Op& op, uint32_t slot) {
    const std::string key = std::to_string(reinterpret_cast<uintptr_t>(op.bindGroup.Get())) + '|' + std::to_string(slot) + '|' + std::to_string(op.wx) + ',' +
                            std::to_string(op.wy) + ',' + std::to_string(op.wz);
    auto it = guardOps.find(key);
    if (it != guardOps.end()) return it->second;
    Op g = op;
    std::vector<std::pair<uint32_t, gpu::Res>> entries;
    entries.emplace_back(0, gpu::Res(op.ub));
    for (const auto& e : op.binds) entries.push_back(e);
    entries.emplace_back(15, gpu::Res(indBuf, uint64_t(slot) * IND_STRIDE, 16));
    g.bindGroup = gpu::bindGroupAt(device, g.pipeline, std::move(entries));
    g.guarded = true;
    guardOps.emplace(key, g);
    return g;
  }

  static uintptr_t idOf(const gpu::Res& r) {
    return reinterpret_cast<uintptr_t>(r.e.buffer ? static_cast<void*>(r.e.buffer.Get()) : static_cast<void*>(r.e.textureView.Get()));
  }
  // An op: a kernel with a uniform block at binding 0, resources at the given bindings and a dispatch size.
  // The uniform block is either built from `words` (owned by the op) or a buffer of the solver (`ownUniform`).
  Op opOf(const wgpu::ComputePipeline& pipeline, const Words& words, const wgpu::Buffer& ownUniform, const Binds& binds, uint32_t gx, uint32_t gy,
          uint32_t gz, const Binds& extra = {}) {
    std::string key = std::to_string(reinterpret_cast<uintptr_t>(pipeline.Get())) + '|';
    for (const auto& [k, b] : binds) key += std::to_string(k) + ':' + std::to_string(idOf(b)) + ',';
    key += '|';
    for (const auto& [k, b] : extra) key += std::to_string(k) + ':' + std::to_string(idOf(b)) + ',';
    key += '|';
    std::vector<uint32_t> data((words.size() + 3) / 4 * 4, 0u);
    for (size_t i = 0; i < words.size(); i++) {
      const Word& w = words[i];
      if (w.type == Word::F) { const float fv = float(w.value); std::memcpy(&data[i], &fv, 4); }
      else if (w.type == Word::I) { const int32_t iv = int32_t(w.value); std::memcpy(&data[i], &iv, 4); }
      else data[i] = uint32_t(w.value);
      key += std::to_string(data[i]) + ',';
    }
    if (ownUniform) key += 'U' + std::to_string(reinterpret_cast<uintptr_t>(ownUniform.Get()));
    key += '|' + std::to_string(gx) + ',' + std::to_string(gy) + ',' + std::to_string(gz);
    auto it = ops.find(key);
    if (it != ops.end()) return it->second;
    wgpu::Buffer ub = ownUniform;
    if (!ub) {
      ub = uniform(data.size() * 4);
      queue.WriteBuffer(ub, 0, data.data(), data.size() * 4);
    }
    std::vector<std::pair<uint32_t, gpu::Res>> entries;
    entries.emplace_back(0, gpu::Res(ub));
    for (const auto& e : binds) entries.push_back(e);
    for (const auto& e : extra) entries.push_back(e);
    Op o2;
    o2.pipeline = pipeline;
    o2.ub = ub;
    o2.binds.assign(entries.begin() + 1, entries.end());
    if (o.guardedDispatch) entries.emplace_back(15, gpu::Res(indAlways));
    o2.bindGroup = gpu::bindGroupAt(device, pipeline, std::move(entries));
    o2.wx = gx; o2.wy = gy; o2.wz = gz;
    ops.emplace(std::move(key), o2);
    return o2;
  }
  Op op3D(const std::string& family, uint32_t level, const Flags& flags, const Words& words, const Binds& binds, uint32_t gx, uint32_t gy, uint32_t gz,
          const Binds& extra = {}) {
    Op op = opOf(pipe(family, level, flags), words, nullptr, binds, gx, gy, gz, extra);
    op.name = family;
    for (const auto& [k, v] : flags) op.name += std::string(" ") + k + "=" + v;
    op.name += " @L" + std::to_string(level);
    op.bytes = 0;
    for (const Binds* bs : {&binds, &extra}) for (const auto& [k, res] : *bs) if (res.e.buffer) op.bytes += res.e.buffer.GetSize();
    return op;
  }
  // op over `threads` invocations in 1D workgroups of 256, folded into two dispatch dimensions
  Op opThreads(const std::string& family, uint32_t level, const Flags& flags, const Words& words, const Binds& binds, uint64_t threads,
               const Binds& extra = {}) {
    const uint64_t nwg = std::max<uint64_t>(1, (threads + 255) / 256);
    const uint32_t wx = uint32_t(std::min<uint64_t>(nwg, 32768)), wy = ceilDiv(nwg, wx);
    return op3D(family, level, flags, words, binds, wx, wy, 1, extra);
  }

  void encode(const wgpu::CommandEncoder& enc, const std::vector<Phase>& phases, const PassTimestamps& ts = nullptr) const {
    for (const Phase& ph : phases) {
      wgpu::ComputePassDescriptor d;
      d.label = ph.name;
      if (ts) d.timestampWrites = ts(ph.name);
      wgpu::ComputePassEncoder pass = enc.BeginComputePass(&d);
      for (const Op& op : ph.ops) {
        pass.SetPipeline(op.pipeline);
        pass.SetBindGroup(0, op.bindGroup);
        if (op.indirect) pass.DispatchWorkgroupsIndirect(op.indirect, op.indirectOffset);
        else pass.DispatchWorkgroups(op.wx, op.wy, op.wz);
      }
      pass.End();
    }
  }
  void submit(const std::vector<Phase>& phases, bool read) {
    wgpu::CommandEncoder enc = device.CreateCommandEncoder();
    encode(enc, phases);
    wgpu::CommandBuffer cb = enc.Finish();
    queue.Submit(1, &cb);
    if (read) slotsRb.request(device, S, SL_NSLOTS * 4);
  }

  // ---------------------------------------------------------------- setup
  void buildLevels() {
    uint32_t nex = g.nx, ney = g.ny, nez = g.nz;
    for (uint32_t l = 0;; l++) {
      Level lv;
      lv.l = l; lv.nex = nex; lv.ney = ney; lv.nez = nez;
      lv.nnx = nex + 1; lv.nny = ney + 1; lv.nnz = nez + 1;
      lv.nn = uint64_t(lv.nnx) * lv.nny * lv.nnz;
      lv.ndof = 3 * lv.nn;
      lv.stride = ceilDiv(lv.nnx, 16) * 16;
      lv.nPlane = uint64_t(lv.stride) * lv.nny * lv.nnz;
      lv.nVec = 3 * lv.nPlane;
      lv.nnzP = ceilDiv(lv.nnz, 2);
      lv.nPlaneP = uint64_t(lv.stride) * lv.nny * lv.nnzP;
      lv.nVecP = 3 * lv.nPlaneP;
      lv.maskStride = ceilDiv(lv.nnx, 8);
      lv.maskWords = uint64_t(lv.maskStride) * lv.nny * lv.nnz;
      lv.ne = uint64_t(nex) * ney * nez;
      lv.neP = uint64_t(nex) * ney * (nez >> 1);
      lv.bz = nez >= 64 ? 16 : 4;
      lv.bzC = (l == 0 && nez >= 128) ? 16 : ((nez / 2) >= 32 ? 8 : 4);
      lv.eScale = pow2Floor(2048.0 / std::max(o.e0 * double(1u << l), 1e-30));
      lv.bScaleMul = std::ldexp(1.0, -int(l));
      levels.push_back(lv);
      if (lv.ndof <= 200 || nex % 2 || ney % 2 || nez % 2) break;  // at most 200 unknowns on the coarsest level
      nex /= 2; ney /= 2; nez /= 2;
    }
    if (levels.back().ndof > 1024)
      throw std::invalid_argument("topopt::Solver: the grid cannot be coarsened far enough; use sizes divisible by a higher power of 2");
    // (the fused stiffness pooling writes level 1 in packed form, which the coarsest level does not use)
    if (levels.size() < 3) throw std::invalid_argument("topopt::Solver: the grid is too small (needs at least three multigrid levels)");
  }

  void alloc() {
    const uint64_t Fb = 4;
    Level& lv0 = levels[0];
    const size_t L = levels.size() - 1;
    aeScale = pow2Floor(8.0 * std::sqrt(double(N)));
    // level-0 displacement and residual (always f32, so the residual and the gate stay exact) and the PCG work vectors
    for (auto& v : vBufs) v = buf(lv0.nVec * Fb);
    r = buf(lv0.nVec * Fb);
    const uint64_t kWords = K() ? lv0.nVecP : lv0.nVec;
    z = buf(kWords * Fb);
    for (auto& p : pBufs) p = buf(kWords * Fb);
    f = buf(16);
    loadU = uniform(48);
    padU = uniform(32);
    const uint32_t zeros[8] = {};
    queue.WriteBuffer(padU, 0, zeros, sizeof zeros);
    padMoveU = uniform(64);
    E = buf(lv0.neP * Fb);
    K0host = computeK0(o.nu);
    K0 = buf(576 * Fb);
    {
      std::vector<float> k(576);
      for (size_t i = 0; i < 576; i++) k[i] = float(K0host[i]);
      queue.WriteBuffer(K0, 0, k.data(), k.size() * 4);
    }
    for (size_t l = 0; l <= L; l++) {
      Level& lv = levels[l];
      lv.MASK = buf(lv.maskWords * 4);
      lv.f16E = l < L;
      lv.f16B = l == 0 ? false : (K() && l < L);
      lv.f16X = l == 0 ? K() : (K() && l < L);
      if (l == 0) {
        lv.E = E;
      } else {
        lv.E = buf((lv.f16E ? lv.neP : lv.ne) * Fb);
        const uint64_t vWords = lv.f16X ? lv.nVecP : lv.nVec;
        lv.b = buf((lv.f16B ? lv.nVecP : lv.nVec) * Fb);
        lv.xA = buf(vWords * Fb);
        if (l < L) lv.xB = buf(vWords * Fb);
      }
    }
    const Level& c = levels[L];
    Ltri = buf(c.ndof * (c.ndof + 1) / 2 * Fb);
    // design: phi always stays f32 (the renderer reads it; the line search needs exact values)
    phi = buf(N * Fb);
    AE = buf(lv0.neP * Fb);
    // The state step is finished before the gradient. The final blur writes dY,
    // so the subsequent relaxation can overwrite dX. Keep z separate: cgxpby
    // includes padded columns in p.r and relies on zero direction padding.
    dX = r;
    dY = buf(lv0.neP * Fb);
    phiR = r;
    // reductions, indirect dispatch and scalar slots
    PART = buf(MAX_PARTS * 32);
    const uint32_t bzd = std::min(lv0.bz, 16u);
    const uint64_t wgNode = uint64_t(ceilDiv(lv0.nnx, 15)) * ceilDiv(lv0.nny, 15) * ceilDiv(lv0.nnz, bzd);
    const uint64_t wgElem = uint64_t(ceilDiv(lv0.nex, 16)) * ceilDiv(lv0.ney, 16) * ceilDiv(lv0.nez, bzd);
    const uint64_t wgGradX = uint64_t(ceilDiv(lv0.nex, 256)) * lv0.ney * ceilDiv(lv0.nez, bzd);
    partBigEntries = std::max<uint64_t>({1024, wgNode, wgElem, wgGradX});
    PART_BIG = buf(partBigEntries * 16);
    indBuf = buf(MAX_IND_SLOTS * IND_STRIDE, wgpu::BufferUsage::Indirect | wgpu::BufferUsage::Uniform);
    {
      // (a buffer of its own: the control kernels, which write the table, bind it too)
      const uint32_t all[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0};
      indAlways = uniform(16);
      queue.WriteBuffer(indAlways, 0, all, sizeof all);
    }
    S = buf(SL_NSLOTS * Fb);
    writeFloats(S, SL_SCALE, {1});
    writeFloats(S, SL_DOBJ_DIRTY, {1, 0});
    writeFloats(S, SL_SC_R_CUR, {1, 1, 1, 1, 1, 1, 1});
  }

  std::vector<uint32_t> packMask(const std::vector<uint8_t>& bits, const Level& lv) const {
    std::vector<uint32_t> out(lv.maskWords, 0u);
    for (uint32_t iz = 0; iz < lv.nnz; iz++) for (uint32_t iy = 0; iy < lv.nny; iy++) {
      const uint64_t rowBase = (uint64_t(iz) * lv.nny + iy) * lv.maskStride, nRow = (uint64_t(iz) * lv.nny + iy) * lv.nnx;
      for (uint32_t ix = 0; ix < lv.nnx; ix++) out[rowBase + (ix >> 3)] |= uint32_t(bits[nRow + ix]) << ((ix & 7) * 4);
    }
    return out;
  }

  void setScene(std::span<const Support> supports) {
    sceneSupports.assign(supports.begin(), supports.end());
    const Level& lv0 = levels[0];
    const uint32_t nx = lv0.nnx, ny = lv0.nny, nz = lv0.nnz;
    freeBits.assign(lv0.nn, 7);
    const double e = 1e-9;
    for (const Support& s : supports) {
      const auto& q = s.rect;
      const uint8_t keep = uint8_t((s.fixX ? 0 : 1) | (s.fixY ? 0 : 2) | (s.fixZ ? 0 : 4));
      auto inside = [&](uint32_t n, uint32_t nel, double lo, double hi) {
        std::vector<uint32_t> idx;
        for (uint32_t i = 0; i < n; i++) { const double x = double(i) / nel; if (!(x < lo - e || x > hi + e)) idx.push_back(i); }
        return idx;
      };
      const auto xs = inside(nx, g.nx, q[0], q[3]), ys = inside(ny, g.ny, q[1], q[4]), zs = inside(nz, g.nz, q[2], q[5]);
      for (uint32_t iz : zs) for (uint32_t iy : ys) for (uint32_t ix : xs) freeBits[(uint64_t(iz) * ny + iy) * nx + ix] &= keep;
    }
    {
      const auto m = packMask(freeBits, lv0);
      queue.WriteBuffer(lv0.MASK, 0, m.data(), m.size() * 4);
    }
    std::vector<uint8_t> prev = freeBits;
    for (size_t l = 1; l < levels.size(); l++) {  // coarse masks by injection
      const Level &c = levels[l], &fl = levels[l - 1];
      std::vector<uint8_t> m(c.nn);
      for (uint32_t Kz = 0; Kz < c.nnz; Kz++) for (uint32_t J = 0; J < c.nny; J++) for (uint32_t I2 = 0; I2 < c.nnx; I2++)
        m[(uint64_t(Kz) * c.nny + J) * c.nnx + I2] = prev[(uint64_t(2 * Kz) * fl.nny + 2 * J) * fl.nnx + 2 * I2];
      const auto packed = packMask(m, c);
      queue.WriteBuffer(c.MASK, 0, packed.data(), packed.size() * 4);
      prev = std::move(m);
    }
    writeFloats(S, SL_STATE + 48, {1, 0, 0});
    writeFloats(S, SL_SCALE, {1});
    haveScene = true;
  }

  void initDynScalesFromFy(double fy) {
    const double absFy = std::max(std::fabs(fy), 1e-20);
    const float scR0 = float(pow2Floor(std::min(1e16, std::max(1e-16, 4.0 / absFy))));
    const float scZ0 = float(pow2Floor(std::min(1e16, std::max(1e-16, 4.0 / (absFy * 16.0)))));
    writeFloats(S, SL_SC_R_CUR, {scR0, scZ0, scZ0, scR0, scZ0, scR0, scZ0});
  }

  void setLoad(const Load& ld) {
    if (!haveScene) throw std::logic_error("topopt::Solver: call setScene before setLoad");
    if (useRibbonLoad) { useRibbonLoad = false; progs.clear(); }
    load = ld;
    const double nelx = g.nx, nely = g.ny, nelz = g.nz;
    const int64_t nx = g.nx + 1, ny = g.ny + 1, nz = g.nz + 1;
    auto cl = [](double v, int64_t n) { return int64_t(std::min(double(n - 1), std::max(0.0, v))); };
    const int64_t iy = cl(jsnum::round(ld.cy * nely), ny);
    const double hw = ld.w * nelx / 2;
    const int64_t ix0 = cl(jsnum::round(ld.cx * nelx - hw), nx), ix1 = cl(std::max(double(ix0), jsnum::round(ld.cx * nelx + hw)), nx);
    const double hz = ld.wz >= 0 ? ld.wz * nelz / 2 : hw;
    const int64_t iz0 = cl(jsnum::round(ld.cz * nelz - hz), nz), iz1 = cl(std::max(double(iz0), jsnum::round(ld.cz * nelz + hz)), nz);
    const double cnt = double((ix1 - ix0 + 1) * (iz1 - iz0 + 1)), fy = -ld.F / cnt;
    lastFy = fy;
    double ff = 0;
    for (int64_t iz = iz0; iz <= iz1; iz++) for (int64_t ix = ix0; ix <= ix1; ix++)
      ff += double((freeBits[size_t((iz * ny + iy) * nx + ix)] >> 1) & 1) * fy * fy;
    fNorm = std::sqrt(ff);
    uint32_t lu[12] = {uint32_t(nx), uint32_t(ny), uint32_t(nz), uint32_t(iy), uint32_t(ix0), uint32_t(ix1), uint32_t(iz0), uint32_t(iz1), 0, 0, 0, 0};
    const float fyf = float(fy);
    std::memcpy(&lu[8], &fyf, 4);
    queue.WriteBuffer(loadU, 0, lu, sizeof lu);
    writeFloats(S, SL_FF, {float(ff)});
    writeFloats(S, SL_STATE + 48, {1, 0, 0});
    writeFloats(S, SL_SCALE, {1});
    initDynScalesFromFy(fy);
    patch = Patch{uint32_t(ix0), uint32_t(ix1), uint32_t(iy), uint32_t(iz0), uint32_t(iz1)};
    haveLoad = true;
    activityDirty = true;
    updateLoadPad();
    if (useLoadPad() && phase == InitPhase::Ready && iter > 0) {
      // the pad follows the load: recorded at the start of the next update (see encodeControls)
      padMovePending = true;
      writeFloats(S, SL_DOBJ_DIRTY, {1});
    }
  }

  void updateLoadPad() {
    const int64_t pad = std::max<int64_t>(0, int64_t(jsnum::round(double(o.loadPad))));
    if (!pad || !patch) {
      padBox.reset();
      const uint32_t zeros[8] = {};
      queue.WriteBuffer(padU, 0, zeros, sizeof zeros);
      return;
    }
    const int64_t nelx = g.nx, nely = g.ny, nelz = g.nz, iy = patch->iy;
    const int64_t x0 = std::min<int64_t>(patch->ix0, nelx - 1), x1 = std::max(x0, std::min<int64_t>(int64_t(patch->ix1) - 1, nelx - 1));
    const int64_t z0 = std::min<int64_t>(patch->iz0, nelz - 1), z1 = std::max(z0, std::min<int64_t>(int64_t(patch->iz1) - 1, nelz - 1));
    int64_t y0, y1;
    if (iy >= nely) { y1 = nely - 1; y0 = std::max<int64_t>(0, nely - pad); }
    else if (iy <= 0) { y0 = 0; y1 = std::min(nely - 1, pad - 1); }
    else {
      y0 = std::max<int64_t>(0, iy - (pad + 1) / 2);
      y1 = std::min(nely - 1, y0 + pad - 1);
      y0 = std::max<int64_t>(0, y1 - pad + 1);
    }
    padBox = Box{uint32_t(x0), uint32_t(x1), uint32_t(y0), uint32_t(y1), uint32_t(z0), uint32_t(z1)};
    const uint32_t pu[8] = {uint32_t(x0), uint32_t(x1), uint32_t(y0), uint32_t(y1), uint32_t(z0), uint32_t(z1), 1, 0};
    queue.WriteBuffer(padU, 0, pu, sizeof pu);
  }

  // restore the design under the previous pad, save the design under the new one and make it solid
  Ops opMovePad() {
    const uint64_t pad = uint64_t(std::max<int64_t>(1, int64_t(jsnum::round(double(o.loadPad)))));
    const uint64_t cap = uint64_t(g.nx) * g.nz * pad;
    if (!padSave || padSaveCap < cap) {
      if (padSave) padSave.Destroy();
      padSave = buf(cap * 4);
      padSaveCap = cap;
    }
    uint32_t boxes[16] = {};
    auto put = [&](int at, const std::optional<Box>& b) {
      if (!b) return;
      const uint32_t v[8] = {b->x0, b->x1, b->y0, b->y1, b->z0, b->z1, 1, 0};
      std::copy(v, v + 8, boxes + at);
    };
    put(0, padPrev);
    put(8, padBox);
    queue.WriteBuffer(padMoveU, 0, boxes, sizeof boxes);
    padPrev = padBox;
    const uint64_t nwg = std::max<uint64_t>(1, (cap + 255) / 256);
    const uint32_t wx = uint32_t(std::min<uint64_t>(nwg, 32768)), wy = ceilDiv(nwg, wx);
    Ops out;
    for (const char* m : {"restore", "save"}) out.push_back(op3D("padmove", 0, {{"MODE", m}}, dpWords(), {{1, phi}, {2, padSave}}, wx, wy, 1, {{9, padMoveU}}));
    return out;
  }

  // ---------------------------------------------------------------- prescribed regions and the ribbon load
  void ensureRegionBuffers(bool needRibbonLoad) {
    if (g.nx % 16) throw std::invalid_argument("topopt::Solver: regions need nx to be a multiple of 16");
    if (!regMask) {
      regMask = buf((N >> 4) * 4);
      phiSave = buf(N * 4);
      regU = uniform(64 + kMaxPrimitives * 48);
    }
    if (needRibbonLoad && !loadTex) {
      wgpu::TextureDescriptor td;
      td.label = "topopt.solver.loadMap";
      td.size = {levels[0].nnx, levels[0].nnz, 1};
      td.format = wgpu::TextureFormat::R32Uint;
      td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::StorageBinding;
      loadTex = device.CreateTexture(&td);
      loadTexView = loadTex.CreateView();
    }
  }

  // the primitives with their bounding boxes (the kernel culls with them), and for a ribbon load the node range of
  // the loaded ribbons
  void writeRegionUniforms(bool initOnly) { writeRegionUniforms(initOnly, regU); }
  void writeRegionUniforms(bool initOnly, const wgpu::Buffer& target) {
    const std::vector<Primitive>& prims = lastPrims;
    const bool ribbonLoad = useRibbonLoad;
    const double h = 1.0 / g.ny;
    const size_t count = std::min(prims.size(), kMaxPrimitives);
    std::vector<uint32_t> u(16 + kMaxPrimitives * 12, 0u);
    auto putF = [&](size_t word, double v) { const float fv = float(v); std::memcpy(&u[word], &fv, 4); };
    double gMin[3] = {1e9, 1e9, 1e9}, gMax[3] = {-1e9, -1e9, -1e9};
    const Level& lv0 = levels[0];
    double lix0 = lv0.nnx, lix1 = 0, liy0 = lv0.nny, liy1 = 0, liz0 = lv0.nnz, liz1 = 0;
    bool hasLoaded = false;
    auto cl = [](double v, double n) { return std::min(n - 1, std::max(0.0, v)); };
    for (size_t k = 0; k < count; k++) {
      const Primitive& pr = prims[k];
      const size_t off = 16 + k * 12;
      const auto& a = pr.a;
      const auto& b = pr.kind == Primitive::Kind::Sphere ? pr.a : pr.b;
      const double r = pr.r, t = pr.t;
      const bool ribbon = pr.kind == Primitive::Kind::Ribbon;
      putF(off + 0, a[0]); putF(off + 1, a[1]); putF(off + 2, a[2]); putF(off + 3, r);
      putF(off + 4, b[0]); putF(off + 5, b[1]); putF(off + 6, b[2]); putF(off + 7, t);
      const double hrCells = ribbon && pr.headroom > 0 ? std::min(65535.0, std::max(0.0, jsnum::round(pr.headroom / h))) : 0;
      const double hrFracU = ribbon && pr.headroomWidthFrac > 0 ? std::min(65535.0, std::max(1.0, jsnum::round(pr.headroomWidthFrac * 1000))) : 0;
      const uint32_t extra = hrCells > 0 ? ((uint32_t(hrFracU) << 16) | uint32_t(hrCells)) : 0;
      u[off + 8] = uint32_t(pr.kind); u[off + 9] = uint32_t(pr.role); u[off + 10] = pr.flags; u[off + 11] = extra;
      double x0, y0, z0, x1, y1, z1;
      if (pr.kind == Primitive::Kind::Box) {
        x0 = std::min(a[0], b[0]); y0 = std::min(a[1], b[1]); z0 = std::min(a[2], b[2]);
        x1 = std::max(a[0], b[0]); y1 = std::max(a[1], b[1]); z1 = std::max(a[2], b[2]);
      } else if (ribbon) {
        const double hrMul = hrCells > 0 && hrFracU > 0 ? std::max(1.0, hrFracU * 0.001) : 1;
        const double pad = r * hrMul + h;
        x0 = std::min(a[0], b[0]) - pad; x1 = std::max(a[0], b[0]) + pad;
        z0 = std::min(a[2], b[2]) - pad; z1 = std::max(a[2], b[2]) + pad;
        y0 = std::min(a[1], b[1]) - t - 2 * h; y1 = std::max(a[1], b[1]) + (hrCells + 2) * h;
        if (ribbonLoad && (pr.flags & 1)) {
          hasLoaded = true;
          const double thickC = std::max(1.0, jsnum::round(t / h));
          lix0 = std::min(lix0, cl(std::floor(x0 / h) - 1, lv0.nnx));
          lix1 = std::max(lix1, cl(std::ceil(x1 / h) + 1, lv0.nnx));
          liy0 = std::min(liy0, cl(std::floor(std::min(a[1], b[1]) / h) - 2, lv0.nny));
          liy1 = std::max(liy1, cl(std::max(std::ceil(std::max(a[1], b[1]) / h) + 2, thickC + 1), lv0.nny));
          liz0 = std::min(liz0, cl(std::floor(z0 / h) - 1, lv0.nnz));
          liz1 = std::max(liz1, cl(std::ceil(z1 / h) + 1, lv0.nnz));
        }
      } else if (pr.kind == Primitive::Kind::Capsule) {
        x0 = std::min(a[0], b[0]) - r; x1 = std::max(a[0], b[0]) + r;
        y0 = std::min(a[1], b[1]) - r; y1 = std::max(a[1], b[1]) + r;
        z0 = std::min(a[2], b[2]) - r; z1 = std::max(a[2], b[2]) + r;
      } else {
        x0 = a[0] - r; x1 = a[0] + r; y0 = a[1] - r; y1 = a[1] + r; z0 = a[2] - r; z1 = a[2] + r;
      }
      gMin[0] = std::min(gMin[0], x0); gMin[1] = std::min(gMin[1], y0); gMin[2] = std::min(gMin[2], z0);
      gMax[0] = std::max(gMax[0], x1); gMax[1] = std::max(gMax[1], y1); gMax[2] = std::max(gMax[2], z1);
    }
    if (count == 0) { for (int i = 0; i < 3; i++) { gMin[i] = 1; gMax[i] = 0; } }
    else { for (int i = 0; i < 3; i++) { gMin[i] -= 2 * h; gMax[i] += 2 * h; } }
    u[0] = g.nx; u[1] = g.ny; u[2] = g.nz; u[3] = uint32_t(count);
    putF(4, h); u[5] = initOnly ? 1 : 0; u[6] = lv0.nnx; u[7] = lv0.nny;
    putF(8, gMin[0]); putF(9, gMin[1]); putF(10, gMin[2]); putF(11, lv0.nnz);
    putF(12, gMax[0]); putF(13, gMax[1]); putF(14, gMax[2]); putF(15, lastTotalF);
    queue.WriteBuffer(target, 0, u.data(), (16 + count * 12) * 4);
    if (ribbonLoad) {
      if (!hasLoaded) { lix0 = 1; lix1 = 0; liy0 = 1; liy1 = 0; liz0 = 1; liz1 = 0; }
      uint32_t lu[12] = {lv0.nnx, lv0.nny, lv0.nnz, uint32_t(liy0), uint32_t(lix0), uint32_t(lix1), uint32_t(liz0), uint32_t(liz1), 0, uint32_t(liy1), 0, 0};
      queue.WriteBuffer(loadU, 0, lu, sizeof lu);
    }
  }
  // re-evaluates the region mask; restores the design where a region left, saves it where one arrived
  Op opRegionUpdate() { return opRegionUpdate(regU); }
  Op opRegionUpdate(const wgpu::Buffer& uniforms) {
    const uint64_t totalW = uint64_t(g.nx >> 4) * g.ny * g.nz;
    const uint64_t nwg = std::max<uint64_t>(1, (totalW + 255) / 256);
    const uint32_t wx = uint32_t(std::min<uint64_t>(nwg, 32768)), wy = ceilDiv(nwg, wx);
    Op op = opOf(pipe("regupd", 0), {}, uniforms, {{1, phi}, {2, phiSave}, {3, regMask}}, wx, wy, 1);
    op.name = "regupd @L0"; op.bytes = phi.GetSize() + phiSave.GetSize() + regMask.GetSize();
    return op;
  }
  // the load map of the loaded ribbons (top node per column) and the force per node from the exact node count
  void opRibbonLoadOps(Ops& out, double totalF, uint32_t scaleMode) {
    const Level& lv0 = levels[0];
    const uint32_t gx = ceilDiv(lv0.nnx, 16), gz = ceilDiv(lv0.nnz, 16);
    out.push_back(opOf(pipe("loadmap", 0), {}, regU, {{1, lv0.MASK}, {2, loadTexView}, {3, PART_BIG}}, gx, gz, 1));
    out.back().name = "loadmap @L0";
    out.push_back(op3D("finload", 0, {}, {U(double(gx) * gz), U(scaleMode), F(totalF), U(0)}, {{1, PART_BIG}, {2, S}}, 1, 1, 1));
  }
  void setPrimitives(std::span<const Primitive> prims, const RegionOptions& ro) {
    if (prims.size() > kMaxPrimitives) throw std::invalid_argument("topopt::Solver: too many primitives");
    ensureRegionBuffers(ro.ribbonLoad);
    if (!useRegions || useRibbonLoad != ro.ribbonLoad) progs.clear();
    useRegions = true;
    useRibbonLoad = ro.ribbonLoad;
    lastPrims.assign(prims.begin(), prims.end());
    lastTotalF = ro.totalF;
    writeRegionUniforms(false);
    if (phase != InitPhase::Ready) return;  // init() evaluates the regions
    regionsPending = true;                  // recorded at the start of the next update (see encodeControls)
    if (!ro.ribbonLoad) writeFloats(S, SL_DOBJ_DIRTY, {1});
  }
  void clearRegions() {
    if (!useRegions && !useRibbonLoad) return;
    useRegions = false; useRibbonLoad = false; regionsPending = false;
    lastPrims.clear();
    progs.clear();
  }
  Binds loadBinds() const { return useRibbonLoad ? Binds{{9, loadU}, {10, loadTexView}} : Binds{{9, loadU}}; }

  // ---------------------------------------------------------------- sparse stepping
  // The void around the structure takes most of the grid, and nearly all of the work of an update streams over it.
  // A sparse update runs the level-0 kernels only on the tiles that touch the active set: the bricks that hold
  // material (phi > sparsePhiTol) grown by sparseRings bricks. Outside it the displacement stays as it is and acts
  // as boundary data; every sparsePeriod-th update is a dense one, which moves the void's displacement, measures how
  // much of the energy error sits there and lets the next updates be sparse only while that is small against the
  // gate's tolerance. The design, the coarse levels and all statistics are as in the dense update.
  void writeBrickUniform() {
    const Level& lv = levels[0];
    uint32_t u[20] = {g.nx, g.ny, g.nz, nbx, nby, nbz, wpr, uint32_t(std::max(0, o.sparseRings)), 0, lv.nnx, lv.nny, lv.nnz, 0, 0, 0, 0, 0, 0, 0, lv.maskStride};
    const float tol = float(o.sparsePhiTol);
    std::memcpy(&u[8], &tol, 4);
    if (patch && !useRibbonLoad) {  // the bricks under the load patch are always active
      auto lo = [](uint32_t n) { return (n > 0 ? n - 1 : 0) >> 2; };
      auto hi = [](uint32_t n, uint32_t ne) { return std::min(n, ne - 1) >> 2; };
      u[12] = lo(patch->ix0); u[13] = hi(patch->ix1, g.nx);
      u[14] = lo(patch->iy); u[15] = hi(patch->iy, g.ny);
      u[16] = lo(patch->iz0); u[17] = hi(patch->iz1, g.nz);
      u[18] = 1;
    }
    queue.WriteBuffer(brickU, 0, u, sizeof u);
  }
  void ensureSparse() {
    if (sparseReady) return;
    const Level &lv = levels[0], &c = levels[1];
    nbx = g.nx / 4; nby = g.ny / 4; nbz = g.nz / 4; wpr = ceilDiv(nbx, 32);
    const uint64_t words = uint64_t(wpr) * nby * nbz;
    brickU = uniform(80);
    Mb = buf(words * 4); Db = buf(words * 4); DUb = buf(words * 4); Dlast = buf(words * 4);
    MASKS = buf(lv.maskWords * 4);
    {
      const uint32_t nm = uint32_t(std::min<size_t>(size_t(std::max(0, o.sparseCoarseMasks)), levels.size() >= 2 ? levels.size() - 2 : 0));
      actMask.assign(nm + 1, nullptr); actMaskU.assign(nm + 1, nullptr);
      for (uint32_t l = 1; l <= nm; l++) {
        const Level& cl = levels[l];
        actMask[l] = buf(cl.maskWords * 4);
        actMaskU[l] = uniform(16);
        const uint32_t u[4] = {l, cl.maskStride, cl.nny, cl.nnz};
        queue.WriteBuffer(actMaskU[l], 0, u, sizeof u);
      }
    }
    COUNTS = buf(64);
    PART_STATS = buf(partBigEntries * 16);
    uint32_t counts[16] = {};
    auto mk = [&](Tiling& t, uint32_t slot, std::array<uint32_t, 3> nt, std::array<int32_t, 3> s, std::array<int32_t, 3> org, std::array<int32_t, 3> h1) {
      t.ntx = nt[0]; t.nty = nt[1]; t.ntz = nt[2]; t.slot = slot;
      t.flags = buf(uint64_t(t.count()) * 4);
      t.U = uniform(80);
      const int32_t u[20] = {int32_t(nt[0]), int32_t(nt[1]), int32_t(nt[2]), int32_t(slot), s[0], s[1], s[2], 0, org[0], org[1], org[2], 0, 0, 0, 0, 0, h1[0], h1[1], h1[2], 0};
      queue.WriteBuffer(t.U, 0, u, sizeof u);
      wgpu::TextureDescriptor td;
      td.size = {256, ceilDiv(t.count() + 4, 256), 1};
      td.format = wgpu::TextureFormat::R32Uint;
      td.usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding;
      t.listTex = device.CreateTexture(&td);
      t.list = t.listTex.CreateView();
      counts[slot] = t.count();  // "everything active" until the first activity pass
    };
    const int32_t bz = int32_t(lv.bz), bzC = int32_t(lv.bzC);
    const auto eg = elemGroups();
    // node tiles (residual, smoother): own nodes only. Element tiles (search direction, update): their elements
    // reach one node further. Coarse-node tiles (residual + restriction): fine nodes 2c - 1 .. 2c + 1 of their nodes.
    mk(tNode, 0, {ceilDiv(lv.nnx, 15), ceilDiv(lv.nny, 15), ceilDiv(lv.nnz, lv.bz)}, {15, 15, bz}, {0, 0, 0}, {0, 0, 0});
    mk(tElem, 1, eg, {16, 16, bz}, {0, 0, 0}, {1, 1, 1});
    mk(tElemU, 2, eg, {16, 16, bz}, {0, 0, 0}, {1, 1, 1});
    mk(tCoarse, 3, {ceilDiv(c.nnx, 7), ceilDiv(c.nny, 7), ceilDiv(c.nnz, lv.bzC)}, {14, 14, 2 * bzC}, {-1, -1, -1}, {1, 1, 1});
    // cell tiles of the design step's line search and step
    mk(tDesign, 4, designGroups(), {16, 16, int32_t(std::min(lv.bz, 16u))}, {0, 0, 0}, {0, 0, 0});
    queue.WriteBuffer(COUNTS, 0, counts, sizeof counts);
    if (o.sparseBlurMask && actMask.size() > 1 && levels.size() > 2) {
      // tiles in units of this grid's nodes: a node of level 1 is every second node, one of level 2 every fourth
      auto mkFlags = [&](Tiling& t, std::array<uint32_t, 3> nt, std::array<int32_t, 3> s, int32_t org, int32_t h1) {
        t.ntx = nt[0]; t.nty = nt[1]; t.ntz = nt[2]; t.slot = 15;
        t.flags = buf(uint64_t(t.count()) * 4);
        t.U = uniform(80);
        const int32_t u[20] = {int32_t(nt[0]), int32_t(nt[1]), int32_t(nt[2]), 15, s[0], s[1], s[2], 0, org, org, org, 0, 0, 0, 0, 0, h1, h1, h1, 0};
        queue.WriteBuffer(t.U, 0, u, sizeof u);
        const std::vector<uint32_t> ones(t.count(), 1u);  // "everything active" until the first activity pass
        queue.WriteBuffer(t.flags, 0, ones.data(), ones.size() * 4);
      };
      const Level &l1 = levels[1], &l2 = levels[2];
      // smoother: nodes [15 t, 15 t + 14] of level 1 (z: [bz t, bz t + bz - 1])
      mkFlags(tL1, {ceilDiv(l1.nnx, 15), ceilDiv(l1.nny, 15), ceilDiv(l1.nnz, l1.bz)}, {30, 30, 2 * int32_t(l1.bz)}, 0, -1);
      // residual + restriction: nodes [7 t, 7 t + 6] of level 2 (z: [bzC t, ...]), each from the nodes 2 c - 1 .. 2 c + 1 of level 1
      mkFlags(tL1R, {ceilDiv(l2.nnx, 7), ceilDiv(l2.nny, 7), ceilDiv(l2.nnz, l1.bzC)}, {28, 28, 4 * int32_t(l1.bzC)}, -2, 1);
      // first sweep: nodes [16 t, 16 t + 15] of level 1 in one plane of z, or in a pair of planes when z is packed
      const bool pairZ = l1.f16B || l1.f16X;
      mkFlags(tL1J, {ceilDiv(l1.nnx, 16), ceilDiv(l1.nny, 16), pairZ ? l1.nnzP : l1.nnz}, {32, 32, pairZ ? 4 : 2}, 0, -1);
    }
    if (o.sparseBlurMask) {
      // (zero = "skip nothing" until the first activity pass has written the tile flags and these words)
      for (int i = 0; i < 5; i++) {
        const auto gr = blurGroups(BLUR_AXIS[i]), ce = blurCells(BLUR_AXIS[i]);
        blurSkip[i] = buf(uint64_t(gr[0]) * gr[1] * gr[2] * 4);
        blurSkipU[i] = uniform(80);
        // (parts of 16 cells inside a workgroup's box, a bit each: blurmask.wgsl with BITS)
        const uint32_t parts = (ce[0] / 16) | (std::max(1u, ce[1] / 16) << 8) | (std::max(1u, ce[2] / 16) << 16);
        const uint32_t u[20] = {gr[0], gr[1], gr[2], BLUR_MARGIN[i][0], ce[0], ce[1], ce[2], BLUR_MARGIN[i][1], tDesign.ntx, tDesign.nty, tDesign.ntz,
                                BLUR_MARGIN[i][2], 16, 16, std::min(lv.bz, 16u), parts, lv.nex, lv.ney, lv.nez, 0};
        queue.WriteBuffer(blurSkipU[i], 0, u, sizeof u);
      }
      const auto gg = gradGroups();
      gradSkip = buf(uint64_t(gg[0]) * gg[1] * gg[2] * 4);
      PART_GRAD = buf(uint64_t(gg[0]) * gg[1] * gg[2] * 16);
      gradSkipU = uniform(80);
      const uint32_t gu[20] = {gg[0], gg[1], gg[2], GRAD_MARGIN[0], 256, 1, std::min(lv.bz, 16u), GRAD_MARGIN[1], tDesign.ntx, tDesign.nty, tDesign.ntz,
                               GRAD_MARGIN[2], 16, 16, std::min(lv.bz, 16u), 0, lv.nex, lv.ney, lv.nez, 0};
      queue.WriteBuffer(gradSkipU, 0, gu, sizeof gu);
    }
    writeBrickUniform();
    sparseReady = true;
  }
  Op named(Op op, const char* name, uint64_t bytes = 0) { op.name = name; op.bytes = bytes; return op; }
  // material bricks (scan: from phi), the active set, the mask of its nodes and the tile lists
  Ops activityOps(bool scan) {
    const Level& lv = levels[0];
    const uint64_t words = uint64_t(wpr) * nby * nbz;
    Ops out;
    if (scan) out.push_back(named(opOf(pipe("brickscan", 0), {}, brickU, {{1, phi}, {2, Mb}}, wpr, nby, nbz), "brickscan @L0", phi.GetSize()));
    const uint32_t nwg = ceilDiv(words, 64), wx = std::min(nwg, 32768u);
    out.push_back(named(opOf(pipe("brickdil", 0), {}, brickU, {{1, Mb}, {2, Db}, {3, DUb}, {4, Dlast}}, wx, ceilDiv(nwg, wx), 1), "brickdil @L0"));
    out.push_back(named(opOf(pipe("nodemask", 0), {}, brickU, {{1, lv.MASK}, {2, Db}, {3, MASKS}}, ceilDiv(lv.maskStride, 64), ceilDiv(lv.nny, 16), lv.nnz), "nodemask @L0",
                        2 * MASKS.GetSize()));
    for (uint32_t l = 1; l < actMask.size(); l++) {
      const Level& cl = levels[l];
      out.push_back(named(opOf(pipe("nodemaskc", 0), {}, brickU, {{1, cl.MASK}, {2, Db}, {3, actMask[l]}}, ceilDiv(cl.maskStride, 64), cl.nny, cl.nnz, {{4, gpu::Res(actMaskU[l])}}),
                          "nodemaskc", 2 * actMask[l].GetSize()));
    }
    // (the flags with a thread per tile, then the list in one workgroup: the rebuild runs in every fourth sparse update)
    for (Tiling* tl : {&tNode, &tElem, &tElemU, &tCoarse, &tDesign}) {
      const uint32_t fw = ceilDiv(tl->count(), 256), fx = std::min(fw, 32768u);
      out.push_back(named(opOf(pipe("tileflag", 0), {}, brickU, {{1, tl->U}, {2, tl == &tElemU ? DUb : Db}, {3, tl->flags}}, fx, ceilDiv(fw, fx), 1), "tileflag @L0"));
      out.push_back(named(opOf(pipe("tilelist", 0), {}, tl->U, {{3, tl->flags}, {4, COUNTS}, {5, tl->list}}, 1, 1, 1), "tilelist @L0"));
    }
    for (Tiling* tl : {&tL1, &tL1R, &tL1J}) {
      if (!tl->flags) continue;
      const uint32_t fw = ceilDiv(tl->count(), 256), fx = std::min(fw, 32768u);
      out.push_back(named(opOf(pipe("tileflag", 0, {{"DIRTY", "1"}}), {}, brickU, {{1, tl->U}, {2, Db}, {3, tl->flags}}, fx, ceilDiv(fw, fx), 1), "tileflag @L0"));
    }
    for (int i = 0; i < 5 && blurSkip[0]; i++) {
      const auto gr = blurGroups(BLUR_AXIS[i]);
      const uint64_t nwg = std::max<uint64_t>(1, (uint64_t(gr[0]) * gr[1] * gr[2] + 255) / 256);
      const uint32_t mx = uint32_t(std::min<uint64_t>(nwg, 32768));
      out.push_back(named(opOf(pipe("blurmask", 0, {{"BITS", "1"}}), {}, blurSkipU[i], {{1, tDesign.flags}, {2, blurSkip[i]}}, mx, ceilDiv(nwg, mx), 1), "blurmask @L0"));
    }
    if (gradSkip) {
      const auto gg = gradGroups();
      const uint64_t nwg = std::max<uint64_t>(1, (uint64_t(gg[0]) * gg[1] * gg[2] + 255) / 256);
      const uint32_t mx = uint32_t(std::min<uint64_t>(nwg, 32768));
      out.push_back(named(opOf(pipe("blurmask", 0), {}, gradSkipU, {{1, tDesign.flags}, {2, gradSkip}}, mx, ceilDiv(nwg, mx), 1), "blurmask @L0"));
    }
    return out;
  }
  Op opZero(const wgpu::Buffer& Y, uint64_t words) { return opThreads("zerou", 0, {}, {U(double(words)), U(0), U(0), U(0)}, {{1, Y}}, words); }
  Op opCopyWords(const wgpu::Buffer& Y, const wgpu::Buffer& X, uint64_t words) {
    return opThreads("copyu", 0, {}, {U(double(words)), U(0), U(0), U(0)}, {{1, Y}, {2, X}}, words);
  }
  // the same with few workgroups (16 elements of 16 bytes per thread; the buffers' sizes are multiples of 16 bytes):
  // for copies that are switched on the GPU (see copyb.wgsl)
  Op opCopyBlocks(const wgpu::Buffer& Y, const wgpu::Buffer& X, uint64_t words) {
    const uint64_t n4 = (words + 3) / 4, per = 16;
    const uint64_t nwg = std::max<uint64_t>(1, (n4 + 256 * per - 1) / (256 * per));
    const uint32_t wx = uint32_t(std::min<uint64_t>(nwg, 32768)), wy = ceilDiv(nwg, wx);
    Op op = op3D("copyb", 0, {}, {U(double(n4)), U(double(per)), U(0), U(0)}, {{1, Y}, {2, X}}, wx, wy, 1);
    op.bytes = 2 * words * 4;
    return op;
  }

  // ---------------------------------------------------------------- uniform words
  Words gridWords(const Level& lv) const {
    return {U(lv.nex), U(lv.ney), U(lv.nez), U(lv.nnx), U(lv.nny), U(lv.nnz), U(lv.stride), U(double(lv.nPlane))};
  }
  // gate: the design moves only while r.z (the energy-norm error^2 of the state) <= gateEnergy * f.v
  struct Gate { uint32_t slot; double max; uint32_t ffSlot; };
  Gate gate() const { return {SL_STATE, tightGate && o.gateOnMove > 0 ? std::min(o.gateEnergy, o.gateOnMove) : o.gateEnergy, SL_STATS}; }
  Words dpWords(uint32_t sbase = 0) const {
    const auto& s = o.mmSteps;
    const Gate gt = gate();
    return {U(g.nx), U(g.ny), U(g.nz), U(double(N)),
            F(o.emin), F(o.e0), F(o.volPenalty / double(N)), F(o.gamma / (SIGMA * g.ny * g.ny)),
            F(o.eps), F(o.mmMove), U(sbase), F(s[0]),
            F(s[1]), F(s[2]), F(s[3]), U(gt.slot),
            F(gt.max), U(gt.ffSlot), F(o.scaleMax), U(0)};
  }

  // ---------------------------------------------------------------- state kernels
  // matvec: Y = K X.  resid: Y = B - K X (B = f: the analytic load), optionally with the first smoothing sweep on Y
  // written to zTmpOut in the same pass.
  Op opMat(uint32_t l, bool resid, const wgpu::Buffer& X, const wgpu::Buffer& Y, const wgpu::Buffer& B, const MatOpts& m = {}) {
    const Level& lv = levels[l];
    const bool analyticLoad = resid && l == 0 && B.Get() == f.Get();
    const bool ribbonLoad = analyticLoad && useRibbonLoad;
    const bool doJac0 = resid && bool(m.zTmpOut);
    const bool bF16 = resid && !analyticLoad && lv.f16B;
    const bool zF16 = doJac0 && lv.f16X;
    const bool usesS = m.f16X || bF16 || zF16 || ribbonLoad;
    Binds binds{{1, X}, {2, Y}, {4, lv.E}, {5, m.sparse ? MASKS : lv.MASK}};
    if (resid && !analyticLoad) binds.emplace_back(3, B);
    if (usesS) binds.emplace_back(6, S);
    if (doJac0) binds.emplace_back(7, m.zTmpOut);
    Words words = gridWords(lv);
    for (const Word& w : {F(m.omega0), U(0), U(0), U(0)}) words.push_back(w);
    Flags flags{{"MODE", resid ? "resid" : "matvec"}, {"LOAD", analyticLoad ? (ribbonLoad ? "RL" : "L") : "B"}, {"JAC0", b01(doJac0)},
                {"F16_X", b01(m.f16X)}, {"F16_Z", b01(zF16)}};
    Binds extra = analyticLoad ? loadBinds() : Binds{};
    if (m.sparse) { flags.emplace_back("SPARSE", "1"); extra.emplace_back(11, tNode.list); }
    return op3D("matres", l, flags, words, binds, ceilDiv(lv.nnx, 15), ceilDiv(lv.nny, 15), ceilDiv(lv.nnz, lv.bz), extra);
  }

  // first smoothing sweep from zero: Y = omega * blockdiag^-1 B
  Op opJac0(uint32_t l, const wgpu::Buffer& B, const wgpu::Buffer& Y, double omega) {
    const Level& lv = levels[l];
    const bool usesPairZ = lv.f16B || lv.f16X;
    const uint32_t gx = ceilDiv(lv.nnx, 16), gy = ceilDiv(lv.nny, 16);
    const bool lskip = buildActive && l == 1 && bool(tL1J.flags);  // as in opBlkJacobi
    Words words = gridWords(lv);
    for (const Word& w : {F(omega), U(0), U(0), U(0), F(0), U(0), U(lskip ? gx : 0), U(lskip ? gy : 0)}) words.push_back(w);
    Binds binds{{1, B}, {2, lv.E}, {3, maskOf(l)}, {4, Y}};
    if (usesPairZ) binds.emplace_back(5, S);
    Flags flags{{"F16_B", b01(lv.f16B)}, {"F16_Y", b01(lv.f16X)}};
    if (lskip) { flags.emplace_back("LSKIP", "1"); binds.emplace_back(6, tL1J.flags); }
    return op3D("jac0", l, flags, words, binds, gx, gy, usesPairZ ? lv.nnzP : lv.nnz);
  }

  // block-Jacobi sweep Y = X + omega * blockdiag^-1 (B - K X), optionally after adding the prolonged coarse
  // correction xc, optionally with the dot products r.z and r.r of the result
  void opBlkJacobi(Ops& out, uint32_t l, const wgpu::Buffer& X, const wgpu::Buffer& B, const wgpu::Buffer& Y, double omega, const JacOpts& j = {}) {
    const Level& lv = levels[l];
    const bool doProlong = bool(j.xc);
    const Level* lc = doProlong ? &levels[l + 1] : nullptr;
    const bool f16X = lv.f16X, f16B = lv.f16B, f16Y = lv.f16X, f16XC = doProlong && lc->f16X;
    const bool usesS = f16X || f16B || f16Y || f16XC;
    const uint32_t gx = ceilDiv(lv.nnx, 15), gy = ceilDiv(lv.nny, 15), gz = ceilDiv(lv.nnz, lv.bz);
    // (level 1 of the sparse state step: tiles without an active node are left out, see bjac.wgsl)
    const bool lskip = buildActive && l == 1 && bool(tL1.flags);
    Words words = gridWords(lv);
    for (const Word& w : {F(omega), U(lc ? lc->nny : 0), U(lc ? lc->stride : 0), U(lc ? double(lc->nPlane) : 0), F(0), U(lc ? lc->nnz : 0), U(lskip ? gx : 0),
                          U(lskip ? gy : 0)})
      words.push_back(w);
    Binds binds{{2, B}, {3, lv.E}, {4, j.sparse ? MASKS : maskOf(l)}, {5, Y}, {1, X}};
    if (doProlong) binds.emplace_back(6, j.xc);
    if (j.doDotRZ) binds.emplace_back(7, PART_BIG);
    if (usesS) binds.emplace_back(8, S);
    Flags flags{{"PROLONG", b01(doProlong)}, {"DOT", b01(j.doDotRZ)}, {"F16_X", b01(f16X)}, {"F16_B", b01(f16B)}, {"F16_Y", b01(f16Y)},
                {"F16_XC", b01(f16XC)}};
    if (lskip) { flags.emplace_back("LSKIP", "1"); binds.emplace_back(9, tL1.flags); }
    Binds extra;
    if (j.sparse) { flags.emplace_back("SPARSE", "1"); extra.emplace_back(11, tNode.list); }
    out.push_back(op3D("bjac", l, flags, words, binds, gx, gy, gz, extra));
    if (j.doDotRZ && !j.noReduce)  // the final reduction also updates the f16 scales of the next vectors
      out.push_back(op3D("redvc", 0, {}, {U(double(gx) * gy * gz), I(j.sRZ), I(j.sRR), U(K() ? 1 : 0)}, {{1, PART_BIG}, {2, S}}, 1, 1, 1));
  }

  // BC = restriction of (B - K X) to the next level
  Op opResidRestrict(uint32_t lf, const wgpu::Buffer& X, const wgpu::Buffer& B, const wgpu::Buffer& BC, bool sparse = false) {
    const Level &fl = levels[lf], &c = levels[lf + 1];
    const bool f16X = fl.f16X, f16B = fl.f16B, f16BC = c.f16B;
    const uint32_t gx = ceilDiv(c.nnx, 7), gy = ceilDiv(c.nny, 7);
    const bool lskip = buildActive && lf == 1 && !sparse && bool(tL1R.flags);  // as in opBlkJacobi
    Words words = gridWords(fl);
    for (const Word& w : {U(c.nnx), U(c.nny), U(c.nnz), U(c.stride), U(double(c.nPlane)), F(0), U(lskip ? gx : 0), U(lskip ? gy : 0)}) words.push_back(w);
    Binds binds{{2, B}, {3, fl.E}, {4, sparse ? MASKS : maskOf(lf)}, {5, maskOf(lf + 1)}, {6, BC}, {1, X}};
    if (f16X || f16B || f16BC) binds.emplace_back(7, S);
    Flags flags{{"F16_X", b01(f16X)}, {"F16_B", b01(f16B)}, {"F16_BC", b01(f16BC)}};
    if (lskip) { flags.emplace_back("LSKIP", "1"); binds.emplace_back(8, tL1R.flags); }
    Binds extra;
    if (sparse) { flags.emplace_back("SPARSE", "1"); extra.emplace_back(11, tCoarse.list); }
    return op3D("resrest", lf, flags, words, binds, ceilDiv(c.nnx, 7), ceilDiv(c.nny, 7), ceilDiv(c.nnz, fl.bzC), extra);
  }

  Op opReduceFinalFast(uint64_t nparts, std::array<int, 4> slots, const wgpu::Buffer& parts = nullptr) {
    return op3D("redfin", 0, {}, {U(double(nparts)), I(slots[0]), I(slots[1]), I(slots[2]), I(slots[3]), U(0), U(0), U(0)},
                {{1, parts ? parts : PART_BIG}, {2, S}}, 1, 1, 1);
  }
  // the f16 scales live in the scalar slots; `mode` selects which ones the kernel copies
  void commitScales(Ops& out, uint32_t mode) { if (K()) out.push_back(op3D("commitsc", 0, {}, {U(mode), U(0), U(0), U(0)}, {{1, S}}, 1, 1, 1)); }

  std::array<uint32_t, 3> elemGroups() const {
    const Level& lv = levels[0];
    return {ceilDiv(lv.nex, 16), ceilDiv(lv.ney, 16), ceilDiv(lv.nez, lv.bz)};
  }

  // slot <- Z . K Z for a search direction Z
  void opEnergyDot(Ops& out, const wgpu::Buffer& Z, int slot) {
    const Level& lv = levels[0];
    const auto gr = elemGroups();
    Binds binds{{1, Z}, {2, lv.E}, {3, lv.MASK}, {4, PART_BIG}};
    if (K()) binds.emplace_back(5, S);
    out.push_back(op3D("edot", 0, {{"F16_Z", b01(K())}}, gridWords(lv), binds, gr[0], gr[1], gr[2]));
    out.push_back(opReduceFinalFast(uint64_t(gr[0]) * gr[1] * gr[2], {slot, -1, -1, -1}));
  }

  // pOut = z + beta pIn (beta from the carried r.z), with p.Kp and p.r of the new direction
  // parts: 1 the kernel, 2 the final reduction, 3 both
  void opCgEnergyDot(Ops& out, const wgpu::Buffer& pIn, const wgpu::Buffer& pOut, uint32_t sCurRZ, uint32_t sPrevRZ, uint32_t sPrevOpen, uint32_t sPQ, uint32_t sPR,
                     bool sparse = false, int parts = 3) {
    const Level& lv = levels[0];
    const auto gr = elemGroups();
    Words words = gridWords(lv);
    for (const Word& w : {U(sCurRZ), U(sPrevRZ), U(sPrevOpen), U(0)}) words.push_back(w);
    Flags flags{{"F16_Z", b01(K())}, {"F16_P", b01(K())}};
    Binds extra;
    if (sparse) { flags.emplace_back("SPARSE", "1"); extra.emplace_back(11, tElem.list); }
    if (parts & 1)
      out.push_back(op3D("cgedot", 0, flags, words, {{1, z}, {2, pIn}, {3, r}, {4, lv.E}, {5, sparse ? MASKS : lv.MASK}, {6, S}, {7, pOut}, {8, PART_BIG}}, gr[0],
                         gr[1], gr[2], extra));
    if (parts & 2)
      out.push_back(op3D("redcge", 0, {}, {U(double(gr[0]) * gr[1] * gr[2]), U(sPQ), U(sPR), U(sCurRZ), U(sPrevRZ), U(sPrevOpen), U(0), U(0)},
                         {{1, PART_BIG}, {2, S}}, 1, 1, 1));
  }

  // pBuf = z + beta pBuf in place, with p.r
  void opCgXpbyDot(Ops& out, uint32_t sCurRZ, uint32_t sPrevRZ, uint32_t sPrevOpen, uint32_t sPR, const wgpu::Buffer& pBuf) {
    const Level& lv = levels[0];
    const uint64_t n = K() ? lv.nVecP : lv.nVec;
    const uint32_t nparts = uint32_t(std::min<uint64_t>(MAX_PARTS, std::max<uint64_t>(1, (n + 255) / 256)));
    Words words{U(double(n)), U(sCurRZ), U(sPrevRZ), U(sPrevOpen)};
    if (K()) for (const Word& w : {U(lv.nny), U(lv.nnz), U(lv.stride), U(double(lv.nPlane))}) words.push_back(w);
    out.push_back(op3D("cgxpby", 0, {{"F16_P", b01(K())}, {"F16_Z", b01(K())}}, words, {{1, S}, {2, pBuf}, {3, z}, {4, r}, {5, PART_BIG}}, nparts, 1, 1));
    out.push_back(opReduceFinalFast(nparts, {int(sPR), -1, -1, -1}));
  }

  // doUpdate: vOut = vIn + alpha Z. Always: the element energies AE of the result (the design gradient's source) and
  // the statistics f.v, r.v, |r|^2; the final reduction also judges the gate and commits the f16 scales.
  // With sparse stepping the partial sums of the statistics go to a buffer of their own, in which the tiles outside
  // the active set keep what they contributed when they were last computed. parts: 1 the kernel, 2 the reduction.
  void opVUpdateAEStats(Ops& out, const wgpu::Buffer& vIn, const wgpu::Buffer& Z, const wgpu::Buffer& vOut, uint32_t sRZ, uint32_t sPQ,
                        uint32_t statsBase, uint32_t rrSlot, bool doUpdate, const CgMeta& cg, bool sparse = false, int parts = 3) {
    const Level& lv = levels[0];
    const auto gr = elemGroups();
    Words words = gridWords(lv);
    for (const Word& w : {U(sRZ), U(sPQ), F(1 / (haveCref && Cref != 0 ? Cref : 1.0)), U(0)}) words.push_back(w);
    const wgpu::Buffer& part = o.sparse ? PART_STATS : PART_BIG;
    Binds binds{{1, vIn}, {3, lv.E}, {4, sparse ? MASKS : lv.MASK}, {7, AE}, {8, part}};
    if (doUpdate) { binds.emplace_back(2, Z); binds.emplace_back(5, S); binds.emplace_back(6, vOut); }
    else if (useRibbonLoad) binds.emplace_back(5, S);
    Flags flags{{"UPDATE", b01(doUpdate)}, {"RIBBON", b01(useRibbonLoad)}, {"F16_Z", b01(doUpdate && K())}};
    Binds extra = loadBinds();
    if (sparse) { flags.emplace_back("SPARSE", "1"); extra.emplace_back(11, tElemU.list); }
    if (parts & 1) out.push_back(op3D("vupdae", 0, flags, words, binds, gr[0], gr[1], gr[2], extra));
    const Gate gt = gate();
    if (parts & 2)
      out.push_back(op3D("redstats", 0, {},
                         {U(double(gr[0]) * gr[1] * gr[2]), U(statsBase), U(rrSlot), U(gt.slot), U(gt.ffSlot), F(gt.max), U(cg.sPrevOpen), U(cg.sPrevRZ),
                          U(cg.sPR), U(K() ? 1 : 0), U(0), U(0)},
                         {{1, part}, {2, S}}, 1, 1, 1));
  }

  uint32_t nodalGroups() const { return uint32_t(std::min<uint64_t>(4096, std::max<uint64_t>(1, (levels[0].nVecP + 255) / 256))); }
  Words nodalWords() const {
    const Level& lv = levels[0];
    return {U(lv.nny), U(lv.nnz), U(lv.stride), U(double(lv.nPlane))};
  }
  // plain f32 vector kernels: Y += c * S[ia] / S[id] * X (axpy), Y = X + c * S[ia] / S[id] * Y (xpby), Y = X (copy)
  Op vec(const char* kind, const wgpu::Buffer& Y, const wgpu::Buffer& X, uint64_t n, double c = 1, int ia = -1, int ib = -1, int id = -1) {
    return opThreads("vec", 0, {{"KIND", kind}}, {U(double(n)), F(c), I(ia), I(ib), I(id)}, {{1, S}, {2, Y}, {3, X}}, n);
  }
  // Y = X for two work vectors
  Op opNodalCopy(const wgpu::Buffer& Y, const wgpu::Buffer& X) {
    if (!K()) return vec("copy", Y, X, levels[0].nVec);
    return op3D("ncopy", 0, {}, nodalWords(), {{1, Y}, {2, X}, {3, S}}, nodalGroups(), 1, 1);
  }
  // slot <- A (work vector) . B (f32)
  void opNodalDot(Ops& out, const wgpu::Buffer& A, const wgpu::Buffer& B, int slot) {
    if (!K()) {
      const uint64_t n = levels[0].nVec;
      const uint32_t nparts = uint32_t(std::min<uint64_t>(MAX_PARTS, std::max<uint64_t>(1, (n + 255) / 256)));
      out.push_back(op3D("red", 0, {}, {U(double(n)), U(0), U(0), U(0)}, {{1, PART}, {2, A}, {3, B}}, nparts, 1, 1));
      Words sw{U(nparts), I(slot)};
      for (int k = 1; k < 8; k++) sw.push_back(I(-1));
      out.push_back(op3D("redfinal", 0, {}, sw, {{1, PART}, {2, S}}, 1, 1, 1));
      return;
    }
    const uint32_t nparts = uint32_t(std::min<uint64_t>(MAX_PARTS, std::max<uint64_t>(1, (levels[0].nVecP + 255) / 256)));
    out.push_back(op3D("ndot", 0, {}, nodalWords(), {{1, A}, {2, B}, {3, PART_BIG}, {4, S}}, nparts, 1, 1));
    out.push_back(opReduceFinalFast(nparts, {slot, -1, -1, -1}));
  }
  // axpy: Y (f32) += sgn * S[sNum] / S[sDen] * X (work vector).  xpby: Y = X + S[sNum] / S[sDen] * Y (both work vectors)
  Op opNodalAxpyXpby(bool xpby, const wgpu::Buffer& Y, const wgpu::Buffer& X, uint32_t sNum, uint32_t sDen, double sgn) {
    if (!K()) return vec(xpby ? "xpby" : "axpy", Y, X, levels[0].nVec, sgn, int(sNum), -1, int(sDen));
    Words words = nodalWords();
    for (const Word& w : {U(sNum), U(sDen), F(sgn), U(0)}) words.push_back(w);
    return op3D("naxpby", 0, {{"MODE", xpby ? "xpby" : "axpy"}, {"F16_Y", b01(xpby)}}, words, {{1, S}, {2, Y}, {3, X}}, nodalGroups(), 1, 1);
  }
  // Y (f32) += S[sNum] / S[sDen] * X (work vector)
  Op opSoaAxpy(const wgpu::Buffer& Y, const wgpu::Buffer& X, uint32_t sNum, uint32_t sDen) {
    if (!K()) {
      const uint64_t n = levels[0].nVec;
      const uint32_t nwg = uint32_t(std::min<uint64_t>(4096, std::max<uint64_t>(1, (n + 255) / 256)));
      return op3D("soaaxpy", 0, {{"F16_X", "0"}}, {U(double(n)), U(sNum), U(sDen), U(0)}, {{1, S}, {2, Y}, {3, X}}, nwg, 1, 1);
    }
    Words words = nodalWords();
    for (const Word& w : {U(sNum), U(sDen), U(0), U(0)}) words.push_back(w);
    return op3D("soaaxpy", 0, {{"F16_X", "1"}}, words, {{1, S}, {2, Y}, {3, X}}, nodalGroups(), 1, 1);
  }

  // element stiffness of level lc: mean of its 8 children
  Op opPoolE(uint32_t lc) {
    const Level &c = levels[lc], &fl = levels[lc - 1];
    return opThreads("poolE", lc, {{"F16_C", b01(c.f16E)}}, {U(c.nex), U(c.ney), U(c.nez), U(double(c.ne))}, {{1, fl.E}, {2, c.E}}, c.f16E ? c.neP : c.ne);
  }
  Op interpOp() { return opThreads("interpE16", 0, {}, dpWords(), {{1, phi}, {2, E}}, levels[0].neP); }
  Words coarseWords() const {
    const Level& c = levels.back();
    return {U(c.nex), U(c.ney), U(c.nez), U(double(c.ndof)), U(c.nnx), U(c.nny), U(c.stride), U(double(c.nPlane))};
  }
  Op opCoarseFactor() {
    const Level& c = levels.back();
    return op3D("cfactor", uint32_t(levels.size() - 1), {}, coarseWords(), {{1, Ltri}, {2, c.E}, {3, K0}, {4, c.MASK}}, 1, 1, 1);
  }
  Op opCoarseSolve(const wgpu::Buffer& B, const wgpu::Buffer& X) {
    return op3D("csolve", uint32_t(levels.size() - 1), {}, coarseWords(), {{1, Ltri}, {2, B}, {3, X}, {4, levels.back().MASK}}, 1, 1, 1);
  }
  Ops hierarchyOps(bool skipPool1) {
    Ops out;
    for (uint32_t l = skipPool1 ? 2 : 1; l < levels.size(); l++) out.push_back(opPoolE(l));
    out.push_back(opCoarseFactor());
    return out;
  }

  // Symmetric V-cycle out = M^-1 rhs: pre-smoothing from zero (level 0: one block-Jacobi sweep, coarse levels: two
  // Chebyshev sweeps), fused residual + restriction, exact solve on the coarsest level, prolongation fused into the
  // first post-smoothing sweep. skipL0Jac0: the residual kernel already wrote the first sweep on level 0 into firstSweep.
  void vcycleOps(Ops& out, const wgpu::Buffer& rhs, const wgpu::Buffer& dst, const VcOpts& v) { vcycleFrom(out, 0, rhs, dst, v); }
  // the same from level l down (level l > 0: the solution of its own right-hand side b, in the level's buffer)
  wgpu::Buffer vcycleFrom(Ops& out, uint32_t l, const wgpu::Buffer& b, const wgpu::Buffer& dst, const VcOpts& v) {
    const uint32_t L = uint32_t(levels.size() - 1);
    Level& lv = levels[l];
    if (l == L) {
      out.push_back(opCoarseSolve(b, lv.xA));
      return lv.xA;
    }
    const int deg = l == 0 ? CHEB_DEG0 : CHEB_DEGC;
    const double* preW = deg == 1 ? &w1 : preW2;
    const double* postW = deg == 1 ? &w1 : postW2;
    const wgpu::Buffer bufs[2] = {l == 0 ? dst : lv.xA, l == 0 ? v.firstSweep : lv.xB};
    const wgpu::Buffer nb = levels[l + 1].b;
    int cur = 1;
    if (!(l == 0 && v.skipL0Jac0)) out.push_back(opJac0(l, b, bufs[cur], preW[0]));
    for (int s = 1; s < deg; s++) {
      opBlkJacobi(out, l, bufs[cur], b, bufs[1 - cur], preW[s]);
      cur = 1 - cur;
    }
    out.push_back(opResidRestrict(l, bufs[cur], b, nb));
    const wgpu::Buffer xc = vcycleFrom(out, l + 1, nb, dst, v);
    for (int s = 0; s < deg; s++) {
      JacOpts j;
      if (s == 0) j.xc = xc;
      j.doDotRZ = l == 0 && s == deg - 1 && v.doDotRZ;
      j.sRZ = v.sRZ; j.sRR = v.sRR;
      opBlkJacobi(out, l, bufs[cur], b, bufs[1 - cur], postW[s], j);
      cur = 1 - cur;
    }
    if (cur != 0) throw std::logic_error("topopt::Solver: V-cycle parity");
    return bufs[0];
  }

  // ---------------------------------------------------------------- design kernels
  std::array<uint32_t, 3> designGroups() const {
    const Level& lv = levels[0];
    return {ceilDiv(lv.nex, 16), ceilDiv(lv.ney, 16), ceilDiv(lv.nez, std::min(lv.bz, 16u))};
  }
  // workgroups of the smoothing pass along `axis` and the cells that one of them covers (blur.wgsl)
  std::array<uint32_t, 3> blurGroups(int axis) const {
    const Level& lv = levels[0];
    if (axis == 0) return {ceilDiv(lv.nex, 256), lv.ney, lv.nez >> 1};
    if (axis == 1) return {ceilDiv(lv.nex, 32), ceilDiv(lv.ney, 64), lv.nez >> 1};
    return {ceilDiv(lv.nex, 32), lv.ney, ceilDiv(lv.nez, 64)};
  }
  // workgroups of the gradient pass: 256 cells along x, one along y, a design tile's depth along z
  std::array<uint32_t, 3> gradGroups() const {
    const Level& lv = levels[0];
    return {ceilDiv(lv.nex, 256), lv.ney, ceilDiv(lv.nez, std::min(lv.bz, 16u))};
  }
  static std::array<uint32_t, 3> blurCells(int axis) {
    if (axis == 0) return {256, 1, 2};
    if (axis == 1) return {32, 64, 2};
    return {32, 1, 64};
  }
  // cells that the design step must not move: 0 none, 1 the load pad (a box in a uniform), 2 the region mask
  int maskMode() const { return useRegions ? 2 : (useLoadPad() ? 1 : 0); }
  void bindMask(int mode, Binds& binds, Binds& extra) const {
    if (mode == 2) binds.emplace_back(8, regMask);
    else if (mode == 1) extra.emplace_back(8, padU);
  }

  // OUT = objective gradient, smoothed along x; also the objective's volume and perimeter sums
  // tiled (sparse solver with sparseBlurMask): in updates whose design step runs on the active design tiles, the
  // workgroups without such a tile within reach are left out and keep their sums (shaders/solver/gradbx.wgsl)
  void opGradBlurX(Ops& out, const wgpu::Buffer& OUT, bool tiled = false) {
    const int mode = maskMode();
    const auto gg = gradGroups();
    Binds binds{{1, phi}, {2, AE}, {3, OUT}, {5, tiled ? PART_GRAD : PART_BIG}}, extra;
    bindMask(mode, binds, extra);
    Flags flags{{"MASK", std::to_string(mode)}};
    if (tiled) { flags.emplace_back("TMASK", "1"); binds.emplace_back(9, gradSkip); binds.emplace_back(10, S); binds.emplace_back(11, COUNTS); }
    out.push_back(op3D("gradbx", 0, flags, dpWords(), binds, gg[0], gg[1], gg[2], extra));
    out.push_back(opReduceFinalFast(uint64_t(gg[0]) * gg[1] * gg[2], {int(SL_STATS) + 3, int(SL_STATS) + 4, int(SL_STATS) + 5, int(SL_STATS) + 6},
                                    tiled ? PART_GRAD : PART_BIG));
  }
  // one pass of the wide separable smoothing along `axis`; fuseScale: also apply the trust-region scaling;
  // applyMask: zero the direction in masked cells
  // skip: the variant for the sparse solver; in updates whose design step runs on the active design tiles
  // (S[210]) the workgroups marked in that buffer return at once (see blurmask.wgsl)
  Op opBlur1dWide(int axis, const wgpu::Buffer& X, const wgpu::Buffer& Y, bool fuseScale = false, bool applyMask = false, const wgpu::Buffer& skip = nullptr) {
    const int mode = applyMask && axis == 2 && !fuseScale ? maskMode() : 0;
    const auto gr = blurGroups(axis);
    Words words = dpWords();
    if (fuseScale) words[MV_WORD] = F(o.sdsTau);
    Binds binds{{1, X}, {2, Y}}, extra;
    if (fuseScale) binds.emplace_back(3, phi);
    bindMask(mode, binds, extra);
    Flags flags{{"AXIS", std::to_string(axis)}, {"SCALE", b01(fuseScale)}, {"MASK", std::to_string(mode)}};
    if (skip) { flags.emplace_back("TMASK", "1"); binds.emplace_back(9, skip); binds.emplace_back(10, S); }
    return op3D("blur", 0, flags, words, binds, gr[0], gr[1], gr[2], extra);
  }
  // the five smoothing passes after the first (which opGradBlurX has): y, z with the scaling, x, y, z with the mask
  Ops blurOps(bool tiled) {
    Ops d;
    auto skip = [&](int i) { return tiled ? blurSkip[i] : wgpu::Buffer(nullptr); };
    d.push_back(opBlur1dWide(BLUR_AXIS[0], dX, dY, false, false, skip(0)));
    d.push_back(opBlur1dWide(BLUR_AXIS[1], dY, dX, true, false, skip(1)));
    d.push_back(opBlur1dWide(BLUR_AXIS[2], dX, dY, false, false, skip(2)));
    d.push_back(opBlur1dWide(BLUR_AXIS[3], dY, dX, false, false, skip(3)));
    d.push_back(opBlur1dWide(BLUR_AXIS[4], dX, dY, false, true, skip(4)));
    return d;
  }
  // objective change of the four trial steps along D, then the choice among them
  // parts: 1 the kernel, 2 the choice, 3 both
  void opMmEvalSelect(Ops& out, const wgpu::Buffer& D, uint32_t sb, bool sparse = false, int parts = 3) {
    const auto gr = designGroups();
    Flags flags;
    Binds extra;
    if (sparse) { flags.emplace_back("SPARSE", "1"); extra.emplace_back(11, tDesign.list); }
    if (parts & 1) out.push_back(op3D("mmevald", 0, flags, dpWords(sb), {{1, phi}, {2, AE}, {3, D}, {4, S}, {5, PART_BIG}}, gr[0], gr[1], gr[2], extra));
    Words fw = dpWords(sb);
    fw[NPARTS_WORD] = U(double(gr[0]) * gr[1] * gr[2]);
    if (parts & 2) out.push_back(op3D("mmselfin", 0, {}, fw, {{1, PART_BIG}, {2, S}}, 1, 1, 1));
  }
  // take the chosen step, one Jacobi relaxation of the phase-field terms, new element stiffness and its first pooling
  Op opSelectRelaxInterp(const wgpu::Buffer& D, uint32_t sb, bool sparse = false) {
    const int mode = maskMode();
    const auto gr = designGroups();
    Binds binds{{1, phi}, {2, AE}, {4, S}, {3, D}, {5, phiR}, {6, E}, {7, levels[1].E}}, extra;
    bindMask(mode, binds, extra);
    Flags flags{{"MASK", std::to_string(mode)}};
    if (sparse) { flags.emplace_back("SPARSE", "1"); extra.emplace_back(11, tDesign.list); }
    return op3D("sri", 0, flags, dpWords(sb), binds, gr[0], gr[1], gr[2], extra);
  }
  // volume and perimeter sums of the objective
  void opDobjFast(Ops& out, uint32_t base) {
    const auto gr = designGroups();
    out.push_back(op3D("dobj", 0, {}, dpWords(), {{1, phi}, {2, PART_BIG}}, gr[0], gr[1], gr[2]));
    out.push_back(opReduceFinalFast(uint64_t(gr[0]) * gr[1] * gr[2], {int(base) + 3, int(base) + 4, int(base) + 5, int(base) + 6}));
  }
  // f.x, r.x, |r|^2 and the objective sums
  void statsOps(Ops& out, const wgpu::Buffer& X, const wgpu::Buffer& R, uint32_t base) {
    const Level& lv = levels[0];
    const uint32_t nparts = uint32_t(std::min<uint64_t>(MAX_PARTS, std::max<uint64_t>(1, (lv.nn + 255) / 256)));
    Binds binds{{1, PART_BIG}, {2, X}, {3, R}, {4, lv.MASK}};
    if (useRibbonLoad) binds.emplace_back(5, S);
    out.push_back(op3D("soastats", 0, {{"RIBBON", b01(useRibbonLoad)}}, gridWords(lv), binds, nparts, 1, 1, loadBinds()));
    out.push_back(opReduceFinalFast(nparts, {int(base), int(base) + 1, int(base) + 2, -1}));
    opDobjFast(out, base);
  }

  // ---------------------------------------------------------------- initialization (tight solve for Cref)
  MatOpts residJac0(const wgpu::Buffer& zTmp) { MatOpts m; m.zTmpOut = zTmp; m.omega0 = w1; return m; }

  void startInit() {
    if (!haveScene || !(haveLoad || useRibbonLoad)) throw std::logic_error("topopt::Solver: call setScene and setLoad (or setPrimitives with a ribbon load) before init");
    phase = InitPhase::Tight;
    reinit = false;
    padMovePending = false; regionsPending = false;
    // phi = phi0 (in pieces: no need for a host copy of the whole field), zero displacement
    {
      const std::vector<float> chunk(1 << 18, float(o.phi0));
      for (uint64_t at = 0; at < N; at += chunk.size()) queue.WriteBuffer(phi, at * 4, chunk.data(), std::min<uint64_t>(chunk.size(), N - at) * 4);
      writeFloats(S, SL_DOBJ_DIRTY, {1});
      wgpu::CommandEncoder enc = device.CreateCommandEncoder();
      for (auto& v : vBufs) enc.ClearBuffer(v);
      wgpu::CommandBuffer cb = enc.Finish();
      queue.Submit(1, &cb);
    }
    vIdx = 0;
    writeFloats(S, SL_SCALE, {1});
    writeFloats(S, SL_STATE + 48, {1, 0, 0});
    if (haveLoad) initDynScalesFromFy(lastFy);
    updateLoadPad();
    padPrev.reset();  // phi was just re-initialized: nothing to restore
    if (useRegions && !lastPrims.empty()) {
      // evaluate the regions on the fresh design: nothing to restore, the uniform start value is what they cover
      writeRegionUniforms(true);
      Ops reg{opRegionUpdate()};
      if (useRibbonLoad) opRibbonLoadOps(reg, lastTotalF, 1);
      submit({{"reg_init", reg}}, false);
      writeRegionUniforms(false);
    } else if (useLoadPad()) {
      submit({{"pad", opMovePad()}}, false);
      // under the initial pad there was never any design (only the uniform start value): moving away leaves void
      wgpu::CommandEncoder enc = device.CreateCommandEncoder();
      enc.ClearBuffer(padSave);
      wgpu::CommandBuffer cb = enc.Finish();
      queue.Submit(1, &cb);
    }
    {  // element stiffness of all levels and the coarse factorization
      Ops hier{interpOp()};
      for (const Op& op : hierarchyOps(false)) hier.push_back(op);
      submit({{"hier", hier}}, false);
    }
    // preconditioned CG to a relative residual of 1e-6 (at most 400 iterations), two iterations per batch
    const wgpu::Buffer &X = vBufs[vIdx], &Q = vBufs[1 - vIdx], &R = r, &P = pBufs[0], &Z = z;
    const uint32_t base = SL_TIGHT;
    Ops init;
    commitScales(init, 8);  // start from the open scales
    init.push_back(opMat(0, true, X, R, f, residJac0(pBufs[1])));
    vcycleOps(init, R, Z, {true, int(base) + 1, int(base) + 4, true, pBufs[1]});
    init.push_back(opNodalCopy(P, Z));
    commitScales(init, 1);  // the scale of p = the scale of z
    tightBatch.clear();
    for (int j = 0; j < 2; j++) {
      const uint32_t cur = base + 1 + j, nxt = base + 1 + (1 - j), pq = base + 3;
      MatOpts mv; mv.f16X = K();
      tightBatch.push_back(opMat(0, false, P, Q, nullptr, mv));
      opNodalDot(tightBatch, P, Q, int(pq));
      tightBatch.push_back(opNodalAxpyXpby(false, X, P, cur, pq, 1));
      tightBatch.push_back(vec("axpy", R, Q, levels[0].nVec, -1, int(cur), -1, int(pq)));
      commitScales(tightBatch, 6);
      vcycleOps(tightBatch, R, Z, {true, int(nxt), int(base) + 4, false, pBufs[1]});
      tightBatch.push_back(opNodalAxpyXpby(true, P, Z, nxt, cur, 1));
      commitScales(tightBatch, 1);
    }
    tightIt = 0;
    tightFirst = true;
    submit({{"solve", init}}, true);
  }

  void advanceInit(const std::vector<float>& Sv) {
    if (Sv.empty()) throw std::runtime_error("topopt::Solver: readback failed during init");
    // the norm of a ribbon load comes from the GPU (the load map counts its nodes)
    if (useRibbonLoad && Sv[SL_FF] > 0) fNorm = std::sqrt(double(Sv[SL_FF]));
    if (phase == InitPhase::Tight) {
      const double fn = fNorm != 0 ? fNorm : 1;
      const double rel = std::sqrt(std::max(double(Sv[SL_TIGHT + 4]), 0.0)) / fn;
      if (rel > 1e-6 && tightIt < 400) {
        const int nb = tightIt < 8 ? 1 : 3;
        Ops ph;
        for (int b = 0; b < nb; b++) ph.insert(ph.end(), tightBatch.begin(), tightBatch.end());
        tightIt += 2 * nb;
        submit({{"solve", ph}}, true);
        return;
      }
      // reference compliance of the uniform design
      Ops audit;
      audit.push_back(opMat(0, true, vBufs[vIdx], r, f));
      statsOps(audit, vBufs[vIdx], r, SL_STATS);
      phase = InitPhase::Audit;
      submit({{"s", audit}}, true);
      return;
    }
    if (phase == InitPhase::Audit) {
      Cref = double(Sv[SL_STATS]);
      haveCref = true;
      writeFloats(S, SL_DOBJ_DIRTY, {0, 0});
      progs.clear();
      tightBatch.clear();
      iter = 0;
      phase = InitPhase::Ready;
      if (o.sparse) {
        const std::vector<float> zeros(SL_SP_END - SL_SP_MODE, 0.0f);
        queue.WriteBuffer(S, SL_SP_MODE * 4, zeros.data(), zeros.size() * 4);
        activityDirty = true;
      }
      // the update programs now, so that their pipelines (the guarded variants are used by nothing before) are not
      // compiled inside the first update
      program(0); program(1);
    }
  }

  // ---------------------------------------------------------------- coarse-to-fine start
  // From the uniform start field every cell of the grid is in play and an update costs the most, while the design
  // that emerges is coarse. With coarseStart > 0 a solver of half the resolution (an eighth of the cells) runs the
  // first coarseStart updates; phi() shows its design, every coarse cell as eight cells. Then the design and the
  // displacement are interpolated to this grid, the prescribed regions and the load pad are imposed at this
  // resolution, and the updates continue here.
  bool canCoarseStart() const {
    return (o.coarseStart > 0 || o.coarseOnMove > 0) && g.nx % 8 == 0 && g.ny % 8 == 0 && g.nz % 8 == 0 && (!useRegions || g.nx % 32 == 0);
  }
  SolverParams coarseParams() const {
    SolverParams c = o;
    c.coarseStart = std::min(o.coarseStart2, o.coarseStart);  // its own opening on a quarter of this resolution
    c.coarseStart2 = 0;
    c.coarseOnMove = 0;
    c.coarseAdaptTol = 0;
    c.sparse = false;
    c.loadPad = o.loadPad > 0 ? (o.loadPad + 1) / 2 : 0;
    return c;
  }
  // a ribbon thinner than a cell of the coarse grid would fall between its cell centres
  std::vector<Primitive> coarsePrims() const {
    std::vector<Primitive> v = lastPrims;
    const double hc = 2.0 / g.ny;
    for (Primitive& pr : v) {
      if (pr.kind != Primitive::Kind::Ribbon) continue;
      pr.t = std::max(pr.t, hc);
      // The void kept above a ribbon reaches a little beyond its edges. A strip of fewer than four cells does not
      // keep material from growing up beside the ribbon (the interfaces are about three cells wide), so on the
      // coarse grid it gets at least that width.
      if (pr.headroom > 0 && pr.r > 0 && o.coarseVoidStrip > 0) pr.headroomWidthFrac = std::max(pr.headroomWidthFrac, 1 + o.coarseVoidStrip * hc / pr.r);
    }
    return v;
  }
  void startCoarse() {
    coarsePhase = false; coarseIter = 0; coarseDone = 0; coarseTarget = 0;
    detour = false; adoptPending = false; showPending = false;
    coarseSinceMove = MOVE_GATE_UPDATES;
    if (!canCoarseStart()) { coarse.reset(); return; }
    // the coarse solver is kept for the next restart (its pipelines take longer to build than its buffers cost)
    if (!coarse) coarse = std::make_unique<Solver>(device, Grid{g.nx / 2, g.ny / 2, g.nz / 2}, coarseParams());
    else coarse->setParams(coarseParams());
    coarse->setScene(sceneSupports);
    if (useRegions) {
      const std::vector<Primitive> prims = coarsePrims();
      coarse->setPrimitives(prims, {.ribbonLoad = useRibbonLoad, .totalF = lastTotalF});
    } else {
      coarse->clearRegions();
    }
    if (!useRibbonLoad && haveLoad) coarse->setLoad(load);
    coarse->init();  // (also when only coarseOnMove needs it: its reference compliance comes from here)
    coarsePhase = o.coarseStart > 0;
    coarseTarget = uint64_t(std::max(0, o.coarseStart));
    adaptReset();
  }
  // ---------------------------------------------------------------- the coarse grid on a move of the controls
  // Large rearrangements of the design are much cheaper on the half-resolution grid: an update costs a sixth and moves
  // an interface twice as far. When the load or the regions move while the full grid runs, the coarse grid takes the
  // current design (the mean of 2x2x2 cells; under prescribed material the design that it covers) and displacement,
  // follows the moves, and runs until coarseOnMove updates have passed without a further move. Then the full grid
  // takes over exactly as after the opening. phi() shows the coarse design meanwhile, each coarse cell as eight cells.
  // true when `prims` differs from the current primitives only in void regions (or not at all)
  bool onlyVoidChanged(std::span<const Primitive> prims) const {
    auto same = [](const Primitive& a, const Primitive& b) {
      return a.kind == b.kind && a.role == b.role && a.a == b.a && a.b == b.b && a.r == b.r && a.t == b.t && a.flags == b.flags &&
             a.headroom == b.headroom && a.headroomWidthFrac == b.headroomWidthFrac;
    };
    if (!useRegions || prims.size() != lastPrims.size()) return false;
    for (size_t i = 0; i < prims.size(); i++) {
      if (same(prims[i], lastPrims[i])) continue;
      if (prims[i].role != Primitive::Role::Void || lastPrims[i].role != Primitive::Role::Void) return false;
    }
    return true;
  }
  void controlsMoved() {
    coarseSinceMove = 0;
    if (coarsePhase) {
      // (with coarseAdaptTol a move during the opening makes the rest of it a phase after a move: coarseOnMove at most)
      if (!detour && o.coarseAdaptTol > 0 && o.coarseOnMove > 0) { detour = true; coarseTarget = uint64_t(o.coarseOnMove); }
      if (detour) { coarseDone += coarseIter; coarseIter = 0; }
      adaptReset();
      return;
    }
    if (o.coarseOnMove > 0 && coarse && phase == InitPhase::Ready && (iter > 0 || coarseDone > 0)) adoptPending = true;
  }
  void encodeAdopt(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    Impl& c = *coarse->d_;
    // the controls as they are now (the coarse grid has not seen the moves since it last ran)
    if (useRegions) {
      const std::vector<Primitive> prims = coarsePrims();
      coarse->setPrimitives(prims, {.ribbonLoad = useRibbonLoad, .totalF = lastTotalF});
    } else {
      coarse->clearRegions();
    }
    if (!useRibbonLoad && haveLoad) coarse->setLoad(load);
    {  // the free design, averaged
      int mode = maskMode();
      if (mode == 1 && !(padPrev && padSave)) mode = 0;
      Binds binds{{1, phi}, {2, c.phi}}, extra;
      if (mode == 2) { binds.emplace_back(3, phiSave); binds.emplace_back(8, regMask); }
      if (mode == 1) {
        if (!downPadU) downPadU = uniform(32);
        const uint32_t pu[8] = {padPrev->x0, padPrev->x1, padPrev->y0, padPrev->y1, padPrev->z0, padPrev->z1, 1, 0};
        queue.WriteBuffer(downPadU, 0, pu, sizeof pu);
        binds.emplace_back(3, padSave); extra.emplace_back(8, downPadU);
      }
      encode(enc, {{"adopt", {opThreads("downphi", 0, {{"MASK", std::to_string(mode)}}, {U(c.g.nx), U(c.g.ny), U(c.g.nz), U(double(c.N))}, binds, c.N, extra)}}}, ts);
    }
    // its own regions or pad on that design, as in init (what they cover is not restored when they move on)
    Ops ops;
    c.padMovePending = false; c.regionsPending = false;
    if (c.useRegions && !c.lastPrims.empty()) {
      if (!c.regUInit) c.regUInit = c.uniform(64 + kMaxPrimitives * 48);
      c.writeRegionUniforms(true, c.regUInit);
      c.writeRegionUniforms(false);
      ops.push_back(c.opRegionUpdate(c.regUInit));
      if (c.useRibbonLoad) c.opRibbonLoadOps(ops, c.lastTotalF, 1);
    } else if (c.useLoadPad()) {
      c.updateLoadPad();
      c.padPrev.reset();
      for (const Op& op : c.opMovePad()) ops.push_back(op);
      c.encode(enc, {{"adopt", ops}}, ts);
      ops.clear();
      enc.ClearBuffer(c.padSave);
    }
    // the displacement at the coarse nodes, the stiffness of the adopted design on all levels
    const Level &cl = c.levels[0], &fl = levels[0];
    ops.push_back(c.op3D("downv", 0, {}, {U(cl.nnx), U(cl.nny), U(cl.nnz), U(cl.stride), U(double(cl.nPlane)), U(fl.nny), U(fl.stride), U(double(fl.nPlane))},
                         {{1, vBufs[vIdx]}, {2, c.vBufs[c.vIdx]}, {3, cl.MASK}}, ceilDiv(cl.nnx, 64), cl.nny, cl.nnz));
    ops.push_back(c.interpOp());
    for (const Op& op : c.hierarchyOps(false)) ops.push_back(op);
    // the search direction and the f16 scales start afresh, as after init
    c.writeFloats(c.S, SL_STATE + 48, {1, 0, 0});
    c.writeFloats(c.S, SL_DOBJ_DIRTY, {1});
    c.writeFloats(c.S, SL_SCALE, {1});
    if (c.haveLoad && !c.useRibbonLoad) c.initDynScalesFromFy(c.lastFy);
    c.activityDirty = true;
    c.encode(enc, {{"adopt", ops}}, ts);
    coarsePhase = true; detour = true;
    coarseIter = 0;
    coarseTarget = uint64_t(o.coarseOnMove);
    adaptReset();
  }
  // the coarse grid's design on this grid: for the takeover (interpolated, with the takeover's sharpening), or for
  // phi() while the coarse grid runs (every coarse cell as eight cells, or interpolated with coarseShowLinear)
  Op opUpPhi(bool takeover) {
    const char* mode = takeover ? (o.takeoverSharpen == 1 ? "sharp" : (o.takeoverSharpen == 2 ? "sharpv" : "linear")) : (o.coarseShowLinear ? "linear" : "const");
    return opThreads("upphi", 0, {{"MODE", mode}}, {U(g.nx), U(g.ny), U(g.nz), U(double(N))}, {{1, coarse->phi()}, {2, phi}}, N);
  }
  // the last pass of the coarse phase: this grid takes over
  void encodeTakeover(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    const Level& lv = levels[0];
    const uint32_t cnx = lv.nex / 2 + 1, cny = lv.ney / 2 + 1, cnz = lv.nez / 2 + 1, cstride = ceilDiv(cnx, 16) * 16;
    Ops ops;
    ops.push_back(opUpPhi(true));
    if (useRegions && !lastPrims.empty()) {
      // as in init: the regions are evaluated on the fresh design, there is nothing to restore under them
      if (!regUInit) regUInit = uniform(64 + kMaxPrimitives * 48);
      writeRegionUniforms(true, regUInit);
      writeRegionUniforms(false);
      ops.push_back(opRegionUpdate(regUInit));
      if (useRibbonLoad) opRibbonLoadOps(ops, lastTotalF, 1);
    } else if (useLoadPad()) {
      // as in init: the pad is imposed, and moving it away later leaves void
      updateLoadPad();
      padPrev.reset();
      for (const Op& op : opMovePad()) ops.push_back(op);
      encode(enc, {{"takeover", ops}}, ts);
      ops.clear();
      enc.ClearBuffer(padSave);
    }
    ops.push_back(op3D("upv", 0, {}, {U(lv.nnx), U(lv.nny), U(lv.nnz), U(lv.stride), U(double(lv.nPlane)), U(cny), U(cstride), U(double(cstride) * cny * cnz)},
                       {{1, coarse->displacement()}, {2, vBufs[vIdx]}, {3, lv.MASK}}, ceilDiv(lv.nnx, 64), lv.nny, lv.nnz));
    ops.push_back(interpOp());
    for (const Op& op : hierarchyOps(false)) ops.push_back(op);
    if (o.takeoverScale) {
      // the interpolated displacement, scaled along itself to its energy minimum on this grid: f.v and v.K v from the
      // statistics kernel (which also gives the element energies), then one pass over v
      const CgMeta none{0, 0, 0};
      opVUpdateAEStats(ops, vBufs[vIdx], nullptr, vBufs[vIdx], 0, 0, SL_TAKEOVER, SL_TAKEOVER + 3, false, none);
      ops.push_back(opThreads("vscale", 0, {}, {U(double(levels[0].nVec)), U(SL_TAKEOVER), U(SL_TAKEOVER + 1), U(0)}, {{1, S}, {2, vBufs[vIdx]}}, levels[0].nVec));
    }
    // the search direction and the f16 scales start afresh, as after init
    writeFloats(S, SL_STATE + 48, {1, 0, 0});
    writeFloats(S, SL_DOBJ_DIRTY, {1});
    if (haveLoad && !useRibbonLoad) initDynScalesFromFy(lastFy);
    padMovePending = false; regionsPending = false;
    activityDirty = true;
    if (o.sparse) {  // the first update on this grid is a dense one, whatever the mode was before
      const std::vector<float> zeros(SL_SP_END - SL_SP_MODE, 0.0f);
      queue.WriteBuffer(S, SL_SP_MODE * 4, zeros.data(), zeros.size() * 4);
      writeFloats(S, 161, {0});
    }
    encode(enc, {{"takeover", ops}}, ts);
    coarseDone += coarseIter;
    coarseIter = 0;
    coarsePhase = false; detour = false;
  }

  // ---------------------------------------------------------------- the update program
  // (one per gate as well: the control kernels have the gate's tolerance in their uniforms)
  const Program& program(int parity) {
    const int key = parity + (tightGate ? 2 : 0);
    auto it = progs.find(key);
    if (it != progs.end()) return it->second;
    const wgpu::Buffer &vIn = vBufs[parity], &vOut = vBufs[1 - parity], &pIn = pBufs[parity], &pOut = pBufs[1 - parity];
    // First sweep scratch dies in the final smoother before cgedot writes
    // pOut. Subsequent cycles need pOut and can overwrite pIn.
    const wgpu::Buffer& zTmp = pOut;
    // ops that the control kernels can switch off: their dispatch sizes go through the dispatch table (guarded
    // direct dispatches, or indirect ones with guardedDispatch off)
    std::vector<std::array<uint32_t, 4>> indEntries;
    std::map<std::array<uint32_t, 4>, uint32_t> indMap;
    auto wrapInd = [&](Op op, uint32_t group) {
      const std::array<uint32_t, 4> e{op.wx, op.wy, op.wz, group};
      const std::array<uint32_t, 4> key{group, op.wx, op.wy, op.wz};
      auto f2 = indMap.find(key);
      uint32_t slot;
      if (f2 == indMap.end()) {
        slot = uint32_t(indEntries.size());
        if (slot >= MAX_IND_SLOTS) throw std::logic_error("topopt::Solver: dispatch table is full");
        indMap.emplace(key, slot);
        indEntries.push_back(e);
      } else slot = f2->second;
      if (o.guardedDispatch) return guardedOp(op, slot);
      op.indirect = indBuf;
      op.indirectOffset = uint64_t(slot) * IND_STRIDE;
      return op;
    };
    // the same for kernels that run on a list of tiles: (number of listed tiles, 1, 1) workgroups
    auto wrapList = [&](Op op, uint32_t group, const Tiling& tl) {
      const std::array<uint32_t, 4> e{0, 1, 1, group | ((tl.slot + 1) << 8)};
      const std::array<uint32_t, 4> key{e[3], 0, 0, 0};
      auto f2 = indMap.find(key);
      uint32_t slot;
      if (f2 == indMap.end()) {
        slot = uint32_t(indEntries.size());
        if (slot >= MAX_IND_SLOTS) throw std::logic_error("topopt::Solver: dispatch table is full");
        indMap.emplace(key, slot);
        indEntries.push_back(e);
      } else slot = f2->second;
      if (o.guardedDispatch && tl.count() <= 65535) {
        op.wx = tl.count(); op.wy = 1; op.wz = 1;  // every tile; the workgroups beyond the list's length return
        return guardedOp(op, slot);
      }
      op.indirect = indBuf;
      op.indirectOffset = uint64_t(slot) * IND_STRIDE;
      return op;
    };
    Program pr;
    // state: residual (+ first smoothing sweep), V-cycle, CG direction and step; then, only when the gate is
    // closed, a second CG step (group STATE2)
    const uint32_t rz = SL_STATE, pq = SL_STATE + 1, rr = SL_STATE + 40;
    const CgMeta cg{SL_STATE + 48, SL_STATE + 49, SL_STATE + 50};
    const bool sp = o.sparse;
    size_t modeCtrlAt = 0;
    if (!sp) {
      pr.state.push_back(opMat(0, true, vIn, r, f, residJac0(zTmp)));
      vcycleOps(pr.state, r, z, {true, int(rz), int(rr), true, zTmp});
      opCgEnergyDot(pr.state, pIn, pOut, rz, cg.sPrevRZ, cg.sPrevOpen, pq, cg.sPR);
      opVUpdateAEStats(pr.state, vIn, pOut, vOut, cg.sPR, pq, SL_STATS, rr, true, cg);
    } else {
      // Every level-0 kernel twice: on the whole grid (group DENSE) and on the listed tiles with the mask of the
      // active nodes (group SPARSE); the mode kernel enables one of the two. The coarse levels and the final
      // reductions are shared: a sparse kernel leaves zeros in the partial sums of the tiles it skips.
      ensureSparse();
      const Level& c1 = levels[1];
      Ops& st = pr.state;
      modeCtrlAt = st.size();
      st.emplace_back();
      for (const Op& op : hierarchyOps(true)) st.push_back(wrapInd(op, IND_HIER));
      const auto zeroPart = [&] { return wrapInd(opZero(PART_BIG, partBigEntries * 4), IND_SPARSE); };
      MatOpts ms = residJac0(zTmp);
      ms.sparse = true;
      st.push_back(wrapInd(opMat(0, true, vIn, r, f, residJac0(zTmp)), IND_DENSE));
      st.push_back(wrapList(opMat(0, true, vIn, r, f, ms), IND_SPARSE, tNode));
      st.push_back(wrapInd(opResidRestrict(0, zTmp, r, c1.b), IND_DENSE));
      st.push_back(wrapInd(opZero(c1.b, c1.f16B ? c1.nVecP : c1.nVec), IND_SPARSE));
      const VcOpts vo{true, int(rz), int(rr), true, zTmp};
      wgpu::Buffer xc;
      if (actMask.size() > 1) {
        // sparseCoarseMasks: the sparse state step is a solve on the active nodes with the others held. Its coarse
        // levels hold their nodes outside the active set too, so that the coarse correction fits that problem; the
        // dense step keeps the levels' own masks. Two V-cycles, one per group.
        buildActive = true;
        st.push_back(wrapList(opResidRestrict(0, zTmp, r, c1.b, true), IND_SPARSE, tCoarse));
        Ops vcS;
        xc = vcycleFrom(vcS, 1, c1.b, z, vo);
        buildActive = false;
        Ops vcD;
        if (vcycleFrom(vcD, 1, c1.b, z, vo).Get() != xc.Get() || vcD.size() != vcS.size()) throw std::logic_error("topopt::Solver: V-cycle buffers");
        // The two differ on the levels with a mask of the active nodes only (level 1 in the demos: its mask, and the
        // tiles that the sparse one leaves out): the kernels of the levels below are the same and are dispatched
        // once, for both.
        const size_t masked = actMask.size() - 1;
        auto own = [&](const Op& op) {
          const size_t at = op.name.rfind("@L");
          if (at == std::string::npos) throw std::logic_error("topopt::Solver: V-cycle kernel without a level");
          return size_t(std::atoi(op.name.c_str() + at + 2)) <= masked;
        };
        for (size_t i = 0; i < vcS.size(); i++) {
          if (own(vcS[i]) != own(vcD[i])) throw std::logic_error("topopt::Solver: V-cycle order");
          if (own(vcS[i])) {
            st.push_back(wrapInd(vcS[i], IND_SPARSE));
            st.push_back(wrapInd(vcD[i], IND_DENSE));
          } else {
            st.push_back(wrapInd(vcS[i], IND_STATE1));
          }
        }
        if (tL1.flags) {
          // a sparse state step has zeroed the level-1 tiles that have no active node; a dense one writes other
          // values there (see tL1)
          for (const Tiling* tl : {&tL1, &tL1R, &tL1J}) {
            st.push_back(wrapInd(opTileMark(*tl, 2, 0), IND_SPARSE));
            st.push_back(wrapInd(opTileMark(*tl, 0, 2), IND_DENSE));
          }
        }
      } else {
        st.push_back(wrapList(opResidRestrict(0, zTmp, r, c1.b, true), IND_SPARSE, tCoarse));
        Ops vc;
        xc = vcycleFrom(vc, 1, c1.b, z, vo);
        for (const Op& op : vc) st.push_back(wrapInd(op, IND_STATE1));
      }
      {
        JacOpts j;
        j.xc = xc; j.doDotRZ = true; j.sRZ = int(rz); j.sRR = int(rr); j.noReduce = true;
        Ops d, s2;
        opBlkJacobi(d, 0, zTmp, r, z, w1, j);
        j.sparse = true;
        opBlkJacobi(s2, 0, zTmp, r, z, w1, j);
        st.push_back(wrapInd(d[0], IND_DENSE));
        st.push_back(zeroPart());
        st.push_back(wrapList(s2[0], IND_SPARSE, tNode));
        const uint32_t nparts = tNode.count();
        st.push_back(wrapInd(op3D("redvc", 0, {}, {U(nparts), I(int(rz)), I(int(rr)), U(K() ? 1 : 0)}, {{1, PART_BIG}, {2, S}}, 1, 1, 1), IND_STATE1));
        // dense: how much of r.z lies outside the active set
        st.push_back(wrapInd(op3D("redvoid", 0, {}, {U(nparts), U(0), U(0), U(0)}, {{1, PART_BIG}, {2, tNode.flags}, {3, S}}, 1, 1, 1), IND_DENSE));
      }
      {
        Ops d, s2, red;
        opCgEnergyDot(d, pIn, pOut, rz, cg.sPrevRZ, cg.sPrevOpen, pq, cg.sPR, false, 1);
        opCgEnergyDot(s2, pIn, pOut, rz, cg.sPrevRZ, cg.sPrevOpen, pq, cg.sPR, true, 1);
        opCgEnergyDot(red, pIn, pOut, rz, cg.sPrevRZ, cg.sPrevOpen, pq, cg.sPR, false, 2);
        st.push_back(wrapInd(d[0], IND_DENSE));
        st.push_back(zeroPart());
        st.push_back(wrapList(s2[0], IND_SPARSE, tElem));
        st.push_back(wrapInd(red[0], IND_STATE1));
      }
      {
        Ops d, s2, red;
        opVUpdateAEStats(d, vIn, pOut, vOut, cg.sPR, pq, SL_STATS, rr, true, cg, false, 1);
        opVUpdateAEStats(s2, vIn, pOut, vOut, cg.sPR, pq, SL_STATS, rr, true, cg, true, 1);
        opVUpdateAEStats(red, vIn, pOut, vOut, cg.sPR, pq, SL_STATS, rr, true, cg, false, 2);
        st.push_back(wrapInd(d[0], IND_DENSE));
        st.push_back(wrapList(s2[0], IND_SPARSE, tElemU));
        // An update that skips the state step (see spmode): the displacement goes on unchanged (a step of length
        // zero), which also gives the element energies and the statistics of the new stiffness.
        Ops sk;
        opVUpdateAEStats(sk, vIn, pOut, vOut, SL_ZERO, SL_ZERO, SL_STATS, rr, true, cg, true, 1);
        st.push_back(wrapList(sk[0], IND_SKIP, tElemU));
        st.push_back(red[0]);
      }
    }
    const size_t stateCtrlAt = pr.state.size();
    pr.state.emplace_back();
    std::vector<std::pair<size_t, uint32_t>> laterCtrlAt;  // (gateOnMove) the controls of a third and a fourth step
    {
      auto stepInPlace = [&](uint32_t group) {
        Ops st2;
        st2.push_back(opMat(0, true, vOut, r, f, residJac0(pIn)));
        vcycleOps(st2, r, z, {true, int(rz), int(rr), true, pIn});
        opCgXpbyDot(st2, rz, cg.sPrevRZ, cg.sPrevOpen, cg.sPR, pOut);  // in place, so pOut is current whether or not this ran
        opEnergyDot(st2, pOut, int(pq));
        st2.push_back(opSoaAxpy(vOut, pOut, cg.sPR, pq));
        opVUpdateAEStats(st2, vOut, nullptr, vOut, 0, 0, SL_STATS, rr, false, cg);
        for (const Op& op : st2) pr.state.push_back(wrapInd(op, group));
      };
      stepInPlace(IND_STATE2);
      // Right after a move of the controls the coarse grid's design waits for the tighter gate (gateOnMove). The
      // state step is cheap there, so the update takes up to two more of them: the design then follows a drag in
      // which the controls move with every update, instead of waiting for its end.
      if (!sp && tightGate && o.gateOnMove > 0 && o.gateOnMove < o.gateEnergy) {
        for (uint32_t group : {IND_STATE3, IND_STATE4}) {
          laterCtrlAt.emplace_back(pr.state.size(), group);
          pr.state.emplace_back();
          stepInPlace(group);
        }
      }
    }
    if (sp) {
      // after a dense update the two displacement buffers agree, so that sparse updates can leave tiles alone;
      // and the active set of this state step is remembered (tiles that leave it are written once more)
      pr.state.push_back(wrapInd(opCopyBlocks(vIn, vOut, levels[0].nVec), IND_SYNC));
      pr.state.push_back(opCopyWords(Dlast, Db, uint64_t(wpr) * nby * nbz));
    }
    // stats: the control kernel opens or closes the design groups; objective sums when no design step computes them
    const size_t designCtrlAt = pr.stats.size();
    pr.stats.emplace_back();
    {
      Ops dobj;
      opDobjFast(dobj, SL_STATS);
      for (const Op& op : dobj) pr.stats.push_back(wrapInd(op, IND_DOBJ));
    }
    // design: gradient, smoothing (x, y, z, then x, y, z again), line search, step + relaxation + new stiffness
    {
      const uint32_t sb = SL_MM;
      Ops d;
      opGradBlurX(d, dX, sp && bool(gradSkip));
      if (!sp) {
        for (const Op& op : blurOps(false)) d.push_back(op);
        opMmEvalSelect(d, dY, sb);
        d.push_back(opSelectRelaxInterp(dY, sb));
        d.push_back(vec("copy", phi, phiR, N));
        for (const Op& op : d) pr.design.push_back(wrapInd(op, IND_DESIGN));
      } else {
        // The gradient and the first smoothing pass run on the whole grid (with the objective's sums); the line
        // search, the step and the copy of the new design either on the whole grid or on the tiles of the active set
        // (outside it nothing moves), and the other smoothing passes accordingly (sparseBlurMask: where those tiles
        // need them).
        for (const Op& op : d) pr.design.push_back(wrapInd(op, IND_DESIGN));
        for (const Op& op : blurOps(bool(blurSkip[0]))) pr.design.push_back(wrapInd(op, IND_DESIGN));
        if (gradSkip) {
          // COUNTS[9]: the gradient pass may leave workgroups out in the next update (their sums hold) after a design
          // step on the tiles, not after one on the whole grid; a rebuild of the active set clears it (tilelist.wgsl)
          pr.design.push_back(wrapInd(op3D("setu", 0, {}, {U(9), U(1), U(0), U(0)}, {{1, COUNTS}}, 1, 1, 1), IND_STEP_SPARSE));
          pr.design.push_back(wrapInd(op3D("setu", 0, {}, {U(9), U(0), U(0), U(0)}, {{1, COUNTS}}, 1, 1, 1), IND_STEP_DENSE));
        }
        Ops ev, evS, fin;
        opMmEvalSelect(ev, dY, sb, false, 1);
        opMmEvalSelect(evS, dY, sb, true, 1);
        opMmEvalSelect(fin, dY, sb, false, 2);
        pr.design.push_back(wrapInd(ev[0], IND_STEP_DENSE));
        pr.design.push_back(wrapInd(opZero(PART_BIG, partBigEntries * 4), IND_STEP_SPARSE));
        pr.design.push_back(wrapList(evS[0], IND_STEP_SPARSE, tDesign));
        pr.design.push_back(wrapInd(fin[0], IND_DESIGN));
        pr.design.push_back(wrapInd(opSelectRelaxInterp(dY, sb), IND_STEP_DENSE));
        pr.design.push_back(wrapList(opSelectRelaxInterp(dY, sb, true), IND_STEP_SPARSE, tDesign));
        pr.design.push_back(wrapInd(opCopyBlocks(phi, phiR, N), IND_STEP_DENSE));
        pr.design.push_back(wrapList(op3D("tcopyc", 0, {{"SPARSE", "1"}}, {U(g.nx), U(g.ny), U(g.nz), U(double(N))}, {{1, phi}, {2, phiR}}, 1, 1, 1,
                                          {{11, tDesign.list}}),
                                     IND_STEP_SPARSE, tDesign));
        for (const Op& op : activityOps(true)) pr.design.push_back(wrapInd(op, IND_ACT));  // the design moved: the new active set
      }
    }
    if (!sp) for (const Op& op : hierarchyOps(true)) pr.hier.push_back(wrapInd(op, IND_DESIGN));
    // the table of dispatch sizes that the control kernels copy into the indirect buffer
    {
      std::vector<uint32_t> tbl;
      for (const auto& e : indEntries) tbl.insert(tbl.end(), e.begin(), e.end());
      std::string key;
      for (uint32_t v : tbl) key += std::to_string(v) + ',';
      if (!indTable || key != indTableKey) {
        indTable = buf(tbl.size() * 4);
        queue.WriteBuffer(indTable, 0, tbl.data(), tbl.size() * 4);
        indTableKey = key;
      }
      const Gate gt = gate();
      const double n = double(indEntries.size());
      pr.state[stateCtrlAt] = op3D("stctrl", 0, sp ? Flags{{"SPARSE", "1"}} : Flags{},
                                   {U(n), U(gt.slot), U(gt.ffSlot), F(gt.max), U(IND_STATE2), U(0), U(0), U(0)}, {{1, S}, {2, indTable}, {3, indBuf}}, 1, 1, 1);
      for (const auto& [at, group] : laterCtrlAt)
        pr.state[at] = op3D("stctrl", 0, {}, {U(n), U(gt.slot), U(gt.ffSlot), F(gt.max), U(group), U(1), U(0), U(0)}, {{1, S}, {2, indTable}, {3, indBuf}}, 1, 1, 1);
      if (sp)
        pr.state[modeCtrlAt] = op3D("spmode", 0, {},
                                    {U(n), U(gt.slot), U(gt.ffSlot), F(gt.max), U(double(std::max(1, o.sparsePeriod))), U(tNode.count()),
                                     F(o.sparseMaxActive), F(o.sparseVoidTol), U(cg.sPrevOpen), F(o.sparseCalm), U(double(std::max(1, o.sparseRebuild))),
                                     U(double(std::max(1, o.stateEvery))), F(o.stateSkipTol), F(o.sparseStay), F(o.sparseRebuildRatio), U(pq)},
                                    {{1, S}, {2, indTable}, {3, indBuf}, {4, COUNTS}}, 1, 1, 1);
      pr.stats[designCtrlAt] = op3D("desctrl", 0, sp ? Flags{{"SPARSE", "1"}} : Flags{}, {U(n), U(gt.slot), U(gt.ffSlot), F(gt.max), U(1), U(SL_MM), U(1), U(1),
                                     F(sp ? o.sparseRebuildRatio : 0.0), U(pq), U(cg.sPrevOpen), U(0)},
                                    sp ? Binds{{1, S}, {2, indTable}, {3, indBuf}, {4, COUNTS}} : Binds{{1, S}, {2, indTable}, {3, indBuf}}, 1, 1, 1);
    }
    return progs.emplace(key, std::move(pr)).first->second;
  }

  // what a moved pad or changed regions need before the next update: one pass "ctrl"
  Ops controlOps() {
    Ops ctrl;
    if (padMovePending || regionsPending) {
      if (regionsPending) {
        ctrl.push_back(opRegionUpdate());
        if (useRibbonLoad) opRibbonLoadOps(ctrl, lastTotalF, 2);
      } else {
        ctrl = opMovePad();
      }
      ctrl.push_back(interpOp());
      for (const Op& op : hierarchyOps(false)) ctrl.push_back(op);
      activityDirty = true;
    }
    padMovePending = false; regionsPending = false;
    if (hierPending) {
      for (const Op& op : hierarchyOps(true)) ctrl.push_back(op);
      hierPending = false;
    }
    if (o.sparse && activityDirty) {  // the design, the load or the regions changed outside the design step
      ensureSparse();
      writeBrickUniform();
      // (whatever happened may have run a state step outside the sparse program: the level-1 tiles are not zeroed)
      for (const Tiling* tl : {&tL1, &tL1R, &tL1J}) if (tl->flags) ctrl.push_back(opTileMark(*tl, 0, 2));
      for (const Op& op : activityOps(true)) ctrl.push_back(op);
    }
    activityDirty = false;
    return ctrl;
  }
  void encodeControls(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    if (coarsePhase) { coarse->encodeControls(enc, ts); return; }
    if (phase != InitPhase::Ready || !(padMovePending || regionsPending || hierPending || (o.sparse && activityDirty))) return;
    encode(enc, {{"ctrl", controlOps()}}, ts);
  }

  void encodeStep(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    if (phase != InitPhase::Ready) throw std::logic_error("topopt::Solver: encodeStep before init has finished");
    if (adoptPending && !coarsePhase) {
      adoptPending = false;
      if (coarse && coarse->ready()) encodeAdopt(enc, ts);
    }
    if (coarsePhase) {
      if (coarseIter < coarseTarget) {
        // (gateOnMove) right after a move of the controls the coarse grid's design waits for a more accurate state
        coarse->d_->tightGate = coarseSinceMove < MOVE_GATE_UPDATES;
        if (coarseSinceMove < MOVE_GATE_UPDATES) coarseSinceMove++;
        coarse->encodeStep(enc, ts);
        if (o.deferShow) showPending = true;
        else encode(enc, {{"show", {opUpPhi(false)}}}, ts);
        coarseIter++;
        // (the copy is submitted here, before the host submits this update: the sample is the state before it)
        if (o.coarseAdaptTol > 0 && coarseIter % ADAPT_WINDOW == 0 && !adaptRb.pending()) {
          adaptRb.request(device, coarse->d_->S, 256 * 4);
          adaptIterAt = coarseIter; adaptEpochAt = adaptEpoch;
        }
        return;
      }
      encodeTakeover(enc, ts);
    }
    encodeControls(enc, ts);
    const Program& pr = program(vIdx);
    encode(enc, {{"state", pr.state}, {"stats", pr.stats}, {"design", pr.design}, {"update", pr.hier}}, ts);
    vIdx ^= 1;
    iter++;
  }

  // deferShow: brings phi() up to date with the coarse grid that is running (once per frame instead of per update)
  void encodeShow(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
    if (!coarsePhase || !coarse) { showPending = false; return; }
    coarse->encodeShow(enc, ts);
    if (!showPending) return;
    encode(enc, {{"show", {opUpPhi(false)}}}, ts);
    showPending = false;
  }

  // one update with every kernel in a pass of its own (profiling)
  std::vector<Solver::KernelSpan> encodeStepPerKernel(const wgpu::CommandEncoder& enc, const std::function<const wgpu::PassTimestampWrites*(size_t)>& ts) {
    if (phase != InitPhase::Ready) throw std::logic_error("topopt::Solver: encodeStepPerKernel before init has finished");
    if (coarsePhase) throw std::logic_error("topopt::Solver: encodeStepPerKernel during the coarse start");
    std::vector<Solver::KernelSpan> spans;
    auto run = [&](const char* phaseName, const Ops& list) {
      for (const Op& op : list) {
        wgpu::ComputePassDescriptor d;
        d.label = phaseName;
        if (ts) d.timestampWrites = ts(spans.size());
        wgpu::ComputePassEncoder pass = enc.BeginComputePass(&d);
        pass.SetPipeline(op.pipeline);
        pass.SetBindGroup(0, op.bindGroup);
        if (op.indirect) pass.DispatchWorkgroupsIndirect(op.indirect, op.indirectOffset);
        else pass.DispatchWorkgroups(op.wx, op.wy, op.wz);
        pass.End();
        spans.push_back({phaseName, op.name, op.bytes, bool(op.indirect) || op.guarded});
      }
    };
    if (padMovePending || regionsPending || hierPending || (o.sparse && activityDirty)) run("ctrl", controlOps());
    const Program& pr = program(vIdx);
    run("state", pr.state); run("stats", pr.stats); run("design", pr.design); run("update", pr.hier);
    vIdx ^= 1;
    iter++;
    return spans;
  }

  Stats statsFrom(const std::vector<float>& Sv) {
    if (useRibbonLoad && Sv[SL_FF] > 0) fNorm = std::sqrt(double(Sv[SL_FF]));
    Stats st;
    const uint32_t b = SL_STATS;
    const double fv = Sv[b], rv = Sv[b + 1];
    st.C = (fv + rv) / Cref;  // variational estimate 2 f.v - v.K.v = f.v + r.v
    st.vol = Sv[b + 3];
    st.per = Sv[b + 4];
    st.J = st.C + st.vol + st.per;
    st.volFrac = double(Sv[b + 5]) / double(N);
    st.phiMean = double(Sv[b + 6]) / double(N);
    st.res = std::sqrt(std::max(double(Sv[b + 2]), 0.0)) / (fNorm != 0 ? fNorm : 1);
    if (o.sparse) {
      const double tol = o.gateEnergy * fv;
      st.activeFraction = Sv[SL_SP_MODE + 3] > 0 ? double(Sv[SL_SP_MODE + 2]) / double(Sv[SL_SP_MODE + 3]) : 1;
      st.sparseUpdates = uint64_t(Sv[SL_SP_MODE + 5]); st.denseUpdates = uint64_t(Sv[SL_SP_MODE + 6]);
      st.voidError = tol > 0 ? double(Sv[SL_SP_MODE + 4]) / tol : 0;
    }
    return st;
  }
};

Solver::Solver(const wgpu::Device& device, Grid grid, const SolverParams& params) : d_(std::make_unique<Impl>()) {
  Impl& s = *d_;
  if (!grid.nx || !grid.ny || !grid.nz) throw std::invalid_argument("topopt::Solver: empty grid");
  if (grid.nx % 4 || grid.ny % 4 || grid.nz % 4) throw std::invalid_argument("topopt::Solver: grid sizes must be multiples of 4");
  s.device = device;
  s.queue = device.GetQueue();
  s.g = grid;
  s.o = params;
  s.N = grid.cells();
  s.loadVerifiedVariants();
  s.buildLevels();
  s.alloc();
  if (s.o.sparse) s.ensureSparse();
  s.lmaxElem = elementBlockLmax(s.K0host);
  s.w1 = 0.56 * (3.160256 / s.lmaxElem);
  const double rho = 0.95 * s.lmaxElem, x1 = (5 + std::sqrt(5.0)) / 8, x2 = (5 - std::sqrt(5.0)) / 8;
  s.preW2[0] = 1 / (rho * x1); s.preW2[1] = 1 / (rho * x2);
  s.postW2[0] = s.preW2[1]; s.postW2[1] = s.preW2[0];
}

Solver::~Solver() = default;
Solver::Solver(Solver&&) noexcept = default;
Solver& Solver::operator=(Solver&&) noexcept = default;

Grid Solver::grid() const { return d_->g; }
const SolverParams& Solver::params() const { return d_->o; }

void Solver::setParams(const SolverParams& p) {
  Impl& s = *d_;
  if (p.nu != s.o.nu || p.e0 != s.o.e0 || p.f16Krylov != s.o.f16Krylov)
    throw std::invalid_argument("topopt::Solver: nu, e0 and f16Krylov are fixed at construction");
  const bool padChanged = p.loadPad != s.o.loadPad;
  if (s.o.sparse && !p.sparse) s.hierPending = true;
  s.o = p;
  s.progs.clear();
  if (padChanged) s.updateLoadPad();
  if (p.sparse) { s.ensureSparse(); s.activityDirty = true; }
  if (s.coarsePhase) s.coarse->setParams(s.coarseParams());
}

void Solver::setScene(std::span<const Support> supports) { d_->setScene(supports); }
void Solver::setLoad(const Load& load) {
  d_->setLoad(load);
  if (d_->coarsePhase) d_->coarse->setLoad(load);
  d_->controlsMoved();
}
void Solver::setPrimitives(std::span<const Primitive> primitives, const RegionOptions& options) {
  // A move that changes void regions only (a clearance box pushed through the design) stays on the full grid: where
  // the box cuts the structure, the half-resolution grid reroutes it differently from the full grid (it nucleates
  // material at twice the distance; on the footbridge an arch beside the deck appears that the full grid never
  // grows). Such a move also ends a coarse phase that an earlier move started.
  const bool voidOnly = d_->o.voidMovesOnFullGrid && d_->onlyVoidChanged(primitives);
  d_->setPrimitives(primitives, options);
  if (voidOnly) {
    if (d_->coarsePhase && d_->detour) d_->coarseTarget = d_->coarseIter;
    return;
  }
  if (d_->coarsePhase) {
    const std::vector<Primitive> prims = d_->coarsePrims();
    d_->coarse->setPrimitives(prims, options);
  }
  d_->controlsMoved();
}
void Solver::clearRegions() {
  d_->clearRegions();
  if (d_->coarsePhase) d_->coarse->clearRegions();
}
void Solver::encodeControls(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts) { d_->encodeControls(encoder, ts); }
void Solver::encodeShow(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts) { d_->encodeShow(encoder, ts); }

void Solver::init() {
  Impl& s = *d_;
  s.startCoarse();
  if (s.slotsRb.pending()) { s.reinit = true; s.phase = Impl::InitPhase::Tight; return; }  // restart once the readback in flight is back
  s.startInit();
}

void Solver::update() {
  Impl& s = *d_;
  std::vector<float> Sv;
  if (s.slotsRb.take(Sv)) {
    if (s.reinit) s.startInit();
    else s.advanceInit(Sv);
  }
  if (s.statsRb.take(Sv) && !Sv.empty() && s.haveCref && !s.coarsePhase) {
    s.stats = s.statsFrom(Sv);
    s.stats.iteration = s.statsIter;
    s.statsSerial++;
  }
  if (s.adaptRb.take(Sv) && !Sv.empty() && s.adaptEpochAt == s.adaptEpoch && s.coarsePhase && s.coarse) {
    // coarseAdaptTol: the coarse phase ends when the coarse grid's objective has changed by less than that fraction
    // between two samples (ADAPT_WINDOW updates apart, the gate open at both), not before the phase's minimum length
    const double J = (double(Sv[SL_STATS]) + double(Sv[SL_STATS + 1])) / s.coarse->referenceCompliance() + double(Sv[SL_STATS + 3]) + double(Sv[SL_STATS + 4]);
    const bool valid = Sv[161] < 0.5f && std::isfinite(J) && J > 0;
    // (two windows in a row: the estimate of J carries the state's error, which swings while the design still moves)
    const bool still = valid && s.adaptHavePrev && s.adaptIterAt - s.adaptPrevIter == ADAPT_WINDOW && std::abs(s.adaptPrevJ - J) < s.o.coarseAdaptTol * J;
    s.adaptCalm = still ? s.adaptCalm + 1 : 0;
    const uint64_t least = uint64_t(std::max(0, s.detour ? s.o.coarseAdaptMinMove : s.o.coarseAdaptMinStart));
    if (s.adaptCalm >= 2 && s.adaptIterAt >= least) s.coarseTarget = std::min(s.coarseTarget, s.coarseIter);
    s.adaptHavePrev = valid; s.adaptPrevJ = J; s.adaptPrevIter = s.adaptIterAt;
  }
  if (s.coarse) {  // while the coarse grid runs the opening, the statistics are its statistics
    const uint64_t before = s.coarse->statsSerial();
    s.coarse->update();
    if (s.coarsePhase && s.coarse->statsSerial() != before) {
      s.stats = s.coarse->stats();
      s.stats.coarse = true;
      s.stats.iteration = s.coarseDone + s.coarseIter + s.iter;
      s.statsSerial++;
    }
  }
}

bool Solver::ready() const { return d_->phase == Impl::InitPhase::Ready && (!d_->coarse || d_->coarse->ready()); }
void Solver::encodeStep(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts) { d_->encodeStep(encoder, ts); }
uint64_t Solver::iteration() const { return d_->coarsePhase ? d_->coarseDone + d_->coarseIter + d_->iter : d_->coarseDone + d_->iter; }
bool Solver::onCoarseGrid() const { return d_->coarsePhase; }
bool Solver::pendingDecision() const { return d_->adaptRb.pending(); }

void Solver::requestStats() {
  Impl& s = *d_;
  if (s.coarsePhase) { s.coarse->requestStats(); return; }
  if (s.phase != Impl::InitPhase::Ready || s.statsRb.pending()) return;
  s.statsIter = s.coarseDone + s.iter;
  s.statsRb.request(s.device, s.S, SL_NSLOTS * 4);
}
const Stats& Solver::stats() const { return d_->stats; }
uint64_t Solver::statsSerial() const { return d_->statsSerial; }

const wgpu::Buffer& Solver::phi() const { return d_->phi; }
double Solver::referenceCompliance() const { return d_->Cref; }
const Solver& Solver::activeSolver() const { return d_->coarsePhase ? d_->coarse->activeSolver() : *this; }
const wgpu::Buffer& Solver::scalarSlots() const { return d_->S; }
const wgpu::Buffer& Solver::displacement() const { return d_->vBufs[d_->vIdx]; }
uint64_t Solver::displacementFloats() const { return d_->levels[0].nVec; }
int Solver::levels() const { return int(d_->levels.size()); }
std::vector<Solver::ShaderText> Solver::shaderSources() const { return d_->sources; }
uint64_t Solver::bufferBytes() const { return d_->allocated + (d_->coarse ? d_->coarse->bufferBytes() : 0); }
std::vector<Solver::KernelSpan> Solver::encodeStepPerKernel(const wgpu::CommandEncoder& encoder,
                                                            const std::function<const wgpu::PassTimestampWrites*(size_t)>& ts) {
  return d_->encodeStepPerKernel(encoder, ts);
}

}  // namespace topopt
