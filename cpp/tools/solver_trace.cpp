// Runs a scripted session and records, for every update, its GPU time and the optimizer's scalars: the before / after
// harness for performance work ("time to a design state").
//   topopt_solver_trace [--scene base|corners|deck|footbridge] [--n N] [--updates U] [--runs R] [--out FILE.tsv]
//                       [--drag U0:U1:CY] [--no-script] [--gate G] [--f16 0|1] [--k K] [--dump-phi FILE] [--png FILE]
//                       [--sparse 0|1] [--rings R] [--period P] [--void-tol T] [--calm C] [--settle N]
//                       [--baseline] [--set name=value] [--freeze-at U] [--window W]
// --baseline: the update scheme of the demos at 2beff76 (sparse, 100 coarse updates at the start, library defaults
// otherwise) with this build's dispatches and readback.
// Sessions: the footbridge runs the control part of the recorder's choreography (two spline points dragged, then the
// clearance box; 950 updates); the other scenes run 700 updates and move the load between updates 350 and 362
// (deck: down to half height; base, corners: to y = 0.3). --k K: K updates per recorded step (one encoder);
// --updates then counts steps, and the scripts advance K updates per step.
// Up to 2 * W steps (--window W, default 4) are in flight: the tool blocks only on the oldest of them, with the
// others queued behind it, so that the GPU always has work (an idling GPU lowers its clocks). The summary also
// gives the wall time of the session: it is close to the GPU time when the GPU was busy throughout.
// Per update: GPU ms (timestamp queries around the update; minimum over --runs repetitions of the whole session, which
// is deterministic), whether the energy gate was closed (a second state step ran) and whether the design moved, the
// objective J = C + vol + per, and the material fraction. The summary lists J and material at fixed update counts and
// at fixed amounts of accumulated GPU time.
#include "common/native.h"
#include "common/scenes.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <string>
#include <vector>

namespace {

using app::Vec3;

struct Args {
  std::string scene = "footbridge", out, dumpPhi, png;
  uint32_t n = 256;
  int updates = -1, runs = 1, dragFrom = -1, dragTo = -1, k = 1, f16 = -1, sparse = -1, rings = -1, period = -1, settle = 0, window = 4;
  double calm = -1;
  int coarseStart = -1, freezeAt = -1;
  double dragCy = 0.5, gate = -1, voidTol = -1;
  bool script = true, baseline = false;
  std::vector<std::pair<std::string, double>> sets;  // --set name=value: solver parameters by name
};

double clamp01(double x) { return std::max(0.0, std::min(1.0, x)); }
double ease(double t) { const double c = clamp01(t); return c * c * (3 - 2 * c); }
double mixd(double a, double b, double t) { return a + (b - a) * t; }

// the control part of the recorder's footbridge choreography (cpp/apps/headless/record.cpp)
struct FootbridgeScript {
  app::FootbridgeConfig cfg;
  std::vector<Vec3> ptsStraight, ptsAfterP1, ptsSCurve;
  explicit FootbridgeScript(const app::FootbridgeConfig& c) : cfg(c) {
    const double y0 = cfg.points[0][1];
    ptsStraight = cfg.points;
    ptsAfterP1 = ptsStraight; ptsAfterP1[1] = {0.50, y0, 0.28};
    ptsSCurve = ptsAfterP1; ptsSCurve[3] = {1.50, y0, 0.72};
  }
  static std::vector<Vec3> mix(const std::vector<Vec3>& a, const std::vector<Vec3>& b, double t) {
    std::vector<Vec3> o;
    for (size_t i = 0; i < a.size(); i++) o.push_back({mixd(a[i][0], b[i][0], t), mixd(a[i][1], b[i][1], t), mixd(a[i][2], b[i][2], t)});
    return o;
  }
  // returns true when the controls changed at frame f
  bool at(int f, std::vector<Vec3>& points, app::ClearBox& box) const {
    bool changed = false;
    points = ptsStraight;
    box = cfg.clearBox; box.cz = 1.44;
    if (f >= 230 && f <= 284) { points = mix(ptsStraight, ptsAfterP1, ease((f - 230) / 54.0)); changed = true; }
    else if (f > 284 && f < 360) points = ptsAfterP1;
    else if (f >= 360 && f <= 414) { points = mix(ptsAfterP1, ptsSCurve, ease((f - 360) / 54.0)); changed = true; }
    else if (f > 414) points = ptsSCurve;
    if (f >= 530 && f <= 584) { box.cz = mixd(1.44, 0.50, ease((f - 530) / 54.0)); changed = true; }
    else if (f > 584) box.cz = 0.50;
    return changed;
  }
};

struct Row { double ms = 1e30; bool closed = false, design = false, sparse = false; double J = 0, C = 0, vol = 0, per = 0, volFrac = 0, gate = 0, active = 1, voidErr = 0, step = 0, scale = 0, dpred = 0; bool coarse = false, skip = false; };

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
    if (k == "--scene") a.scene = next();
    else if (k == "--n") a.n = uint32_t(std::atoi(next()));
    else if (k == "--updates") a.updates = std::atoi(next());
    else if (k == "--runs") a.runs = std::atoi(next());
    else if (k == "--out") a.out = next();
    else if (k == "--drag") { if (std::sscanf(next(), "%d:%d:%lf", &a.dragFrom, &a.dragTo, &a.dragCy) != 3) { std::fprintf(stderr, "--drag U0:U1:CY\n"); return 2; } }
    else if (k == "--no-script") a.script = false;
    else if (k == "--baseline") a.baseline = true;
    else if (k == "--gate") a.gate = std::atof(next());
    else if (k == "--f16") a.f16 = std::atoi(next());
    else if (k == "--settle") a.settle = std::atoi(next());
    else if (k == "--calm") a.calm = std::atof(next());
    else if (k == "--coarse-start") a.coarseStart = std::atoi(next());
    else if (k == "--freeze-at") a.freezeAt = std::atoi(next());
    else if (k == "--set") { const std::string kv = next(); const size_t eq = kv.find('='); if (eq == std::string::npos) { std::fprintf(stderr, "--set name=value\n"); return 2; } a.sets.emplace_back(kv.substr(0, eq), std::atof(kv.c_str() + eq + 1)); }
    else if (k == "--sparse") a.sparse = std::atoi(next());
    else if (k == "--rings") a.rings = std::atoi(next());
    else if (k == "--period") a.period = std::atoi(next());
    else if (k == "--void-tol") a.voidTol = std::atof(next());
    else if (k == "--k") a.k = std::max(1, std::atoi(next()));
    else if (k == "--window") a.window = std::max(1, std::atoi(next()));
    else if (k == "--dump-phi") a.dumpPhi = next();
    else if (k == "--png") a.png = next();
    else { std::fprintf(stderr, "usage: topopt_solver_trace [--scene S] [--n N] [--updates U] [--runs R] [--out FILE.tsv] [--drag U0:U1:CY] [--no-script] [--gate G] [--f16 0|1] [--k K] [--window W] [--settle N] [--dump-phi FILE] [--png FILE]\n       [--sparse 0|1] [--coarse-start N] [--rings R] [--period P] [--void-tol T] [--calm C] [--baseline] [--set name=value] [--freeze-at U]\n"); return 2; }
  }
  const app::Scene* sc = app::findScene(a.scene);
  if (!sc) { std::fprintf(stderr, "unknown scene\n"); return 2; }
  if (a.updates < 0) a.updates = sc->footbridge ? 950 : 700;
  if (a.script && !sc->footbridge && a.dragFrom < 0) { a.dragFrom = 350; a.dragTo = 362; a.dragCy = a.scene == "deck" ? 0.5 : 0.3; }
  try {
    app::Gpu gpu = app::createGpu({.verbose = true});
    const topopt::Grid grid{2 * a.n, a.n, a.n};
    topopt::SolverParams params = app::solverParams(*sc);
    if (a.f16 >= 0) params.f16Krylov = a.f16 != 0;
    // without --sparse / --coarse-start: the demos' defaults (apps/common/scenes.h); --sparse 0 --coarse-start 0 --set
    // coarseOnMove=0: the plain solver
    if (a.sparse >= 0) params.sparse = a.sparse > 0;
    if (a.rings >= 0) params.sparseRings = a.rings;
    if (a.period > 0) params.sparsePeriod = a.period;
    if (a.voidTol >= 0) params.sparseVoidTol = a.voidTol;
    if (a.calm >= 0) params.sparseCalm = a.calm;
    if (a.coarseStart >= 0) { params.coarseStart = a.coarseStart; params.coarseStart2 = std::min(params.coarseStart2, params.coarseStart); }
    if (a.gate > 0) params.gateEnergy = a.gate;
    if (a.baseline) {
      // the demos' configuration at 2beff76 (the contest's baseline), run with this build's dispatches and readback:
      // what the changes of the update scheme are worth apart from those. --set guardedDispatch=0 adds the indirect
      // dispatches back.
      const topopt::SolverParams lib;
      params.sparse = true; params.coarseStart = 100; params.coarseStart2 = 0; params.coarseOnMove = 0;
      params.takeoverSharpen = 0; params.takeoverScale = false; params.coarseVoidStrip = 0; params.deferShow = false;
      params.sparsePeriod = lib.sparsePeriod; params.sparseRebuild = lib.sparseRebuild; params.sparseCalm = lib.sparseCalm;
      params.stateEvery = 1; params.sparseStay = 0; params.sparseRings = lib.sparseRings; params.sparseRebuildRatio = 0; params.coarseAdaptTol = 0; params.sparseCoarseMasks = 0; params.sparseBlurMask = false; params.gateOnMove = 0;
    }
    int deckThick = 0;
    double hrFrac = 0, hrHeight = 0;
    for (const auto& [name, v] : a.sets) {
      if (name == "sdsTau") params.sdsTau = v;
      else if (name == "scaleMax") params.scaleMax = v;
      else if (name == "mmMove") params.mmMove = v;
      else if (name == "sparseMaxActive") params.sparseMaxActive = v;
      else if (name == "sparseRebuild") params.sparseRebuild = int(v);
      else if (name == "stateEvery") params.stateEvery = int(v);
      else if (name == "deferShow") params.deferShow = v != 0;
      else if (name == "stateSkipTol") params.stateSkipTol = v;
      else if (name == "voidMovesOnFullGrid") params.voidMovesOnFullGrid = v != 0;
      else if (name == "coarseVoidStrip") params.coarseVoidStrip = v;
      else if (name == "guardedDispatch") params.guardedDispatch = v != 0;
      else if (name == "sparseStay") params.sparseStay = v;
      else if (name == "coarseAdaptTol") params.coarseAdaptTol = v;
      else if (name == "coarseAdaptMinStart") params.coarseAdaptMinStart = int(v);
      else if (name == "coarseAdaptMinMove") params.coarseAdaptMinMove = int(v);
      else if (name == "sparseCoarseMasks") params.sparseCoarseMasks = int(v);
      else if (name == "sparseBlurMask") params.sparseBlurMask = v != 0;
      else if (name == "gateOnMove") params.gateOnMove = v;
      else if (name == "sparseRebuildRatio") params.sparseRebuildRatio = v;
      else if (name == "coarseStart2") params.coarseStart2 = int(v);
      else if (name == "coarseOnMove") params.coarseOnMove = int(v);
      else if (name == "takeoverSharpen") params.takeoverSharpen = int(v);
      else if (name == "takeoverScale") params.takeoverScale = v != 0;
      else if (name == "sparseCalm") params.sparseCalm = v;
      else if (name == "sparsePeriod") params.sparsePeriod = int(v);
      else if (name == "eps") params.eps = v;
      else if (name == "sparsePhiTol") params.sparsePhiTol = v;
      else if (name == "deckThickCells") deckThick = int(v);  // (experiments: the footbridge deck's thickness in cells,
      else if (name == "headroomWidthFrac") hrFrac = v;        //  the width of the void above it relative to the deck's)
      else if (name == "headroom") hrHeight = v;
      else { std::fprintf(stderr, "unknown parameter %s\n", name.c_str()); return 2; }
    }
    // The steps in flight: each has its own timer and its own mappable buffer, which receives the step's timestamps
    // and scalar slots in the step's own command buffer and is mapped right after the submit. The tool blocks only
    // when 2 * window steps are in flight, and then on the oldest one, with the others queued behind it, so the GPU
    // never runs out of work. (A blocking readback submits a copy and waits for it, which drains the queue. With such
    // readbacks per step the GPU idled most of the time, fell into a lower power state with half the memory clock,
    // and cheap updates took 1.6 times as long as they do on a busy GPU.)
    struct Flight { std::unique_ptr<app::GpuTimer> timer; wgpu::Buffer buf; wgpu::Future mapped; bool ok = false; };
    const uint64_t kSlotBytes = 4096 * 4, kFlightBytes = 16 + kSlotBytes;
    std::vector<Flight> ring(2 * size_t(std::max(1, a.window)));
    for (Flight& fl : ring) {
      fl.timer = std::make_unique<app::GpuTimer>(gpu, 1);
      wgpu::BufferDescriptor bd;
      bd.size = kFlightBytes;
      bd.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
      fl.buf = gpu.device.CreateBuffer(&bd);
    }
    if (!ring[0].timer->available()) throw std::runtime_error("this device has no timestamp queries");
    std::vector<Row> rows(size_t(a.updates));
    double wallS = 1e30;  // wall time of the session (minimum over the runs): close to the GPU time when the GPU was busy throughout
    std::unique_ptr<topopt::Solver> solver;
    app::FootbridgeState fb;
    topopt::Load currentLoad = sc->load;
    for (int run = 0; run < a.runs; run++) {
      solver.reset();
      solver = std::make_unique<topopt::Solver>(gpu.device, grid, params);
      solver->setScene(sc->supports);
      std::unique_ptr<FootbridgeScript> script;
      if (sc->footbridge) {
        fb.cfg = app::defaultFootbridgeConfig(grid.lx(), grid.lz());
        if (deckThick > 0) fb.cfg.deckThickCells = deckThick;
        if (hrFrac > 0) fb.cfg.headroomWidthFrac = hrFrac;
        if (hrHeight > 0) fb.cfg.headroom = hrHeight;
        script = std::make_unique<FootbridgeScript>(fb.cfg);
        if (a.script) script->at(0, fb.cfg.points, fb.cfg.clearBox);
        fb.rebuild(grid.ny);
        solver->setPrimitives(fb.prims, {.ribbonLoad = true, .totalF = fb.cfg.totalF});
      } else {
        currentLoad = sc->load;
        solver->setLoad(currentLoad);
      }
      solver->init();
      app::runUntilReady(gpu, *solver);
      struct Pending { int u; size_t slot; bool coarse; double Cref, cells; };  // a submitted step and the grid that ran it
      std::deque<Pending> pending;
      const auto wall0 = std::chrono::steady_clock::now();
      for (int u = 0; u < a.updates; u++) {
        const int tu = u * a.k;  // the scripts are indexed by the update number
        if (a.freezeAt >= 0 && tu == a.freezeAt) {
          // from here on the design stays as it is (a gate that never opens): the rows show the state solver alone,
          // J = the energy estimate of the objective, which rises to the frozen design's J as the state converges
          topopt::SolverParams frozen = params;
          frozen.gateEnergy = 1e-30; frozen.sparse = false; frozen.coarseAdaptTol = 0;
          solver->setParams(frozen);
        }
        if (sc->footbridge) {
          if (a.script && script->at(tu, fb.cfg.points, fb.cfg.clearBox)) {
            fb.rebuild(grid.ny);
            solver->setPrimitives(fb.prims, {.ribbonLoad = true, .totalF = fb.cfg.totalF});
          }
        } else if (a.dragFrom >= 0 && tu + a.k > a.dragFrom && tu <= a.dragTo + a.k - 1) {
          currentLoad.cy = mixd(sc->load.cy, a.dragCy, a.dragTo > a.dragFrom ? clamp01(double(tu - a.dragFrom) / (a.dragTo - a.dragFrom)) : 1.0);
          solver->setLoad(currentLoad);
        }
        const size_t w = size_t(u) % ring.size();
        Flight& fl = ring[w];
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        fl.timer->begin(enc);
        for (int j = 0; j < a.k; j++) solver->encodeStep(enc);
        fl.timer->end(enc);
        fl.timer->resolve(enc);
        // the timestamps, and the scalar slots of the grid that ran the step (a coarser one during the opening and
        // after a move of the controls)
        const topopt::Solver& act = solver->activeSolver();
        enc.CopyBufferToBuffer(fl.timer->resolveBuffer(), 0, fl.buf, 0, 16);
        enc.CopyBufferToBuffer(act.scalarSlots(), 0, fl.buf, 16, kSlotBytes);
        wgpu::CommandBuffer cb = enc.Finish();
        gpu.device.GetQueue().Submit(1, &cb);
        fl.ok = false;
        bool* ok = &fl.ok;
        fl.mapped = fl.buf.MapAsync(wgpu::MapMode::Read, 0, kFlightBytes, wgpu::CallbackMode::WaitAnyOnly,
                                    [ok](wgpu::MapAsyncStatus st, wgpu::StringView) { *ok = st == wgpu::MapAsyncStatus::Success; });
        pending.push_back({u, w, solver->onCoarseGrid(), act.referenceCompliance(), double(act.grid().cells())});
        app::settleDecisions(gpu, *solver);  // (coarseAdaptTol: the session is the same in every run)
        const bool last = u + 1 == a.updates;
        while (!pending.empty() && (last || pending.size() >= ring.size())) {
          const Pending pe = pending.front();
          pending.pop_front();
          Flight& done = ring[pe.slot];
          gpu.instance.WaitAny(done.mapped, UINT64_MAX);
          if (!done.ok) throw std::runtime_error("readback of a step failed");
          const uint8_t* bytes = static_cast<const uint8_t*>(done.buf.GetConstMappedRange(0, kFlightBytes));
          int64_t t[2];
          std::memcpy(t, bytes, 16);
          std::vector<float> S(4096);
          std::memcpy(S.data(), bytes + 16, kSlotBytes);
          done.buf.Unmap();
          Row& r = rows[size_t(pe.u)];
          r.ms = std::min(r.ms, double(t[1] - t[0]) / 1e6);
          const double Cref = pe.Cref;
          r.coarse = pe.coarse;
          const double fv = S[128], rv = S[129];
          r.closed = S[161] > 0.5;
          r.gate = fv != 0 ? double(S[0]) / (params.gateEnergy * fv) : 0;
          r.design = S[0] <= params.gateEnergy * S[128];
          r.C = (fv + rv) / Cref; r.vol = S[131]; r.per = S[132];
          r.J = r.C + r.vol + r.per;
          r.volFrac = double(S[133]) / pe.cells;
          r.sparse = S[200] > 0.5;
          r.active = S[203] > 0 ? double(S[202]) / double(S[203]) : 1;
          r.voidErr = params.gateEnergy * fv > 0 ? double(S[204]) / (params.gateEnergy * fv) : 0;
          r.step = S[262]; r.scale = S[126];  // the design step taken (trial length times scale) and the scale after it
          r.skip = S[212] > 0.5;              // the update had no state step
          // what the design step's surrogate promised for the step it took, relative to J (0: no step)
          r.dpred = S[261] >= 0 && r.J > 0 ? -double(std::min(std::min(S[256], S[257]), std::min(S[258], S[259]))) / r.J : 0;
        }
      }
      gpu.waitIdle();
      wallS = std::min(wallS, std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count());
    }
    if (!a.out.empty()) {
      std::ofstream f(a.out);
      f << "u\tms\tclosed\tdesign\tJ\tC\tvol\tper\tvolFrac\tgate\tsparse\tactive\tvoidErr\tstep\tscale\tcoarse\tskip\tdpred\n";
      char line[360];
      for (size_t u = 0; u < rows.size(); u++) {
        const Row& r = rows[u];
        std::snprintf(line, sizeof line, "%zu\t%.4f\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.4g\t%d\t%.4f\t%.4g\t%.4g\t%.4g\t%d\t%d\t%.4g\n", u, r.ms, int(r.closed), int(r.design), r.J,
                      r.C, r.vol, r.per, r.volFrac, r.gate, int(r.sparse), r.active, r.voidErr, r.step, r.scale, int(r.coarse), int(r.skip), r.dpred);
        f << line;
      }
    }
    double total = 0, closedMs = 0;
    int nClosed = 0, nDesign = 0, nSparse = 0, nCoarse = 0;
    for (const Row& r : rows) nCoarse += r.coarse;
    std::vector<double> ms;
    for (const Row& r : rows) { total += r.ms; ms.push_back(r.ms); if (r.closed) { nClosed++; closedMs += r.ms; } nDesign += r.design; nSparse += r.sparse; }
    std::sort(ms.begin(), ms.end());
    std::printf("%s %ux%ux%u, %d updates (x%d per step), %d run(s): GPU time %.3f s, median %.2f ms/step; gate closed in %d steps (%.3f s); design moved in %d\n",
                sc->key.c_str(), grid.nx, grid.ny, grid.nz, a.updates, a.k, a.runs, total / 1000, ms[ms.size() / 2], nClosed, closedMs / 1000, nDesign);
    std::printf("  wall time of the session %.3f s\n", wallS);
    if (params.sparse) std::printf("  sparse updates: %d of %d; active tiles at the end %.1f%%\n", nSparse, a.updates, 100 * rows.back().active);
    if (nCoarse) std::printf("  updates on a coarser grid: %d of %d\n", nCoarse, a.updates);
    std::printf("  after updates:");
    for (int u : {25, 50, 100, 150, 200, 300, 350, 400, 500, 600, 700, 800, 950}) if (u <= a.updates) std::printf("  %d: J %.4f %.2f%%", u, rows[size_t(u - 1)].J, 100 * rows[size_t(u - 1)].volFrac);
    std::printf("\n  after GPU s:  ");
    double acc = 0;
    size_t at = 0;
    for (double sec : {0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0}) {
      while (at < rows.size() && acc + rows[at].ms <= sec * 1000) acc += rows[at++].ms;
      if (at == 0 || at >= rows.size()) { if (at >= rows.size()) break; continue; }
      std::printf("  %.1f: u%zu J %.4f %.2f%%", sec, at, rows[at - 1].J, 100 * rows[at - 1].volFrac);
    }
    std::printf("\n");
    if (a.settle > 0) {
      // the objective of the final design with a converged state: the design is frozen (a gate that never opens)
      // and the state gets `settle` more updates of two steps each
      topopt::SolverParams frozen = params;
      frozen.gateEnergy = 1e-30; frozen.sparse = false; frozen.coarseAdaptTol = 0;
      solver->setParams(frozen);
      for (int u = 0; u < a.settle; u++) {
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver->encodeStep(enc);
        wgpu::CommandBuffer cb = enc.Finish();
        gpu.device.GetQueue().Submit(1, &cb);
        if (u % 8 == 7) gpu.waitIdle();
      }
      const topopt::Stats st = app::readStats(gpu, *solver);
      std::printf("  final design, state converged (%d more updates): J %.5f = C %.5f + vol %.5f + per %.5f, material %.3f%%, state residual %.2e\n", a.settle, st.J, st.C,
                  st.vol, st.per, 100 * st.volFrac, st.res);
    }
    if (!a.dumpPhi.empty()) {
      {  // (the design of a coarse grid that may still be running)
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver->encodeShow(enc);
        wgpu::CommandBuffer cb = enc.Finish();
        gpu.device.GetQueue().Submit(1, &cb);
      }
      const std::vector<float> phi = gpu.readAs<float>(solver->phi(), 0, grid.cells());
      app::writeFile(a.dumpPhi, phi.data(), phi.size() * 4);
    }
    if (!a.png.empty()) {
      topopt::RendererOptions ro;
      ro.width = 1280; ro.height = 720;
      topopt::Renderer renderer(gpu.device, grid, solver->phi(), ro);
      wgpu::TextureDescriptor td;
      td.size = {ro.width, ro.height, 1};
      td.format = wgpu::TextureFormat::RGBA8Unorm;
      td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
      wgpu::Texture target = gpu.device.CreateTexture(&td);
      wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
      solver->encodeShow(enc);
      renderer.setView(sc->cam, currentLoad, sc->supports, sc->footbridge ? fb.viewExtras(false) : topopt::ViewExtras{});
      renderer.encodeTo(enc, target.CreateView(), wgpu::TextureFormat::RGBA8Unorm);
      wgpu::CommandBuffer cb = enc.Finish();
      gpu.device.GetQueue().Submit(1, &cb);
      const auto px = gpu.readTexture(target, ro.width, ro.height);
      app::writePng(a.png, ro.width, ro.height, px.data());
    }
    gpu.waitIdle();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
