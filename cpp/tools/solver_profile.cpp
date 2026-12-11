// Per-kernel GPU profile of the optimizer's update, and how much of the grid holds material while a scene runs.
//   topopt_solver_profile [--scene base|corners|deck|footbridge] [--n N] [--at U1,U2,...] [--reps R]
//                         [--f16 0|1] [--occupancy EVERY] [--until U]
// --at: after that many updates, R updates are encoded with every kernel in a pass of its own and timed with
// timestamp queries; per kernel the minimum over the updates in which it ran is printed, separately for updates
// with a design step (gate open) and without (gate closed: a second state step runs instead). MB is the total size
// of the buffers the kernel binds, GB/s that size over the time (an upper bound of the achieved bandwidth).
// --occupancy: every EVERY updates, read the design back and print the fraction of cells with material and of
// 8^3 / 4^3 / 16^3 bricks that contain material, alone and with a ring of one brick around them.
#include "common/native.h"
#include "common/scenes.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace {

struct Args {
  std::string scene = "base";
  uint32_t n = 256;
  std::vector<int> at{150};
  int reps = 12, occupancy = 0, until = -1, f16 = -1, sparse = -1, rings = -1, period = -1;
  double voidTol = -1;
  double phiTol = 1e-3, minMs = 0.06;
  std::string dumpPhi;  // write the final design (nx * ny * nz f32) to this file
  bool raw = false;
};

std::vector<int> ints(const char* s) {
  std::vector<int> v;
  for (const char* p = s; *p;) { v.push_back(std::atoi(p)); while (*p && *p != ',') p++; if (*p) p++; }
  return v;
}

void submit(const app::Gpu& gpu, const wgpu::CommandEncoder& enc) {
  wgpu::CommandBuffer cb = enc.Finish();
  gpu.device.GetQueue().Submit(1, &cb);
}

// fraction of bricks of edge B that hold a cell with phi > tol, and the same with one ring of bricks around them
void brickStats(const std::vector<float>& phi, topopt::Grid g, uint32_t B, double tol, double& occ, double& ring) {
  const uint32_t bx = g.nx / B, by = g.ny / B, bz = g.nz / B;
  std::vector<uint8_t> a(size_t(bx) * by * bz, 0);
  for (uint32_t z = 0; z < g.nz; z++) for (uint32_t y = 0; y < g.ny; y++) {
    const float* row = &phi[(size_t(z) * g.ny + y) * g.nx];
    uint8_t* arow = &a[(size_t(z / B) * by + y / B) * bx];
    for (uint32_t x = 0; x < g.nx; x++) if (row[x] > tol) arow[x / B] = 1;
  }
  size_t n0 = 0, n1 = 0;
  for (uint32_t z = 0; z < bz; z++) for (uint32_t y = 0; y < by; y++) for (uint32_t x = 0; x < bx; x++) {
    n0 += a[(size_t(z) * by + y) * bx + x];
    bool any = false;
    for (int dz = -1; dz <= 1 && !any; dz++) for (int dy = -1; dy <= 1 && !any; dy++) for (int dx = -1; dx <= 1 && !any; dx++) {
      const int X = int(x) + dx, Y = int(y) + dy, Z = int(z) + dz;
      if (X >= 0 && Y >= 0 && Z >= 0 && X < int(bx) && Y < int(by) && Z < int(bz)) any = a[(size_t(Z) * by + Y) * bx + X] != 0;
    }
    n1 += any;
  }
  occ = double(n0) / double(a.size()); ring = double(n1) / double(a.size());
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
    if (k == "--scene") a.scene = next();
    else if (k == "--n") a.n = uint32_t(std::atoi(next()));
    else if (k == "--at") a.at = ints(next());
    else if (k == "--reps") a.reps = std::atoi(next());
    else if (k == "--occupancy") a.occupancy = std::atoi(next());
    else if (k == "--until") a.until = std::atoi(next());
    else if (k == "--f16") a.f16 = std::atoi(next());
    else if (k == "--sparse") a.sparse = std::atoi(next());
    else if (k == "--rings") a.rings = std::atoi(next());
    else if (k == "--period") a.period = std::atoi(next());
    else if (k == "--void-tol") a.voidTol = std::atof(next());
    else if (k == "--tol") a.phiTol = std::atof(next());
    else if (k == "--min-ms") a.minMs = std::atof(next());
    else if (k == "--dump-phi") a.dumpPhi = next();
    else if (k == "--raw") a.raw = true;
    else { std::fprintf(stderr, "usage: topopt_solver_profile [--scene S] [--n N] [--at U1,U2,...] [--reps R] [--f16 0|1] [--occupancy EVERY] [--until U] [--tol T]\n"); return 2; }
  }
  const app::Scene* sc = app::findScene(a.scene);
  if (!sc) { std::fprintf(stderr, "unknown scene\n"); return 2; }
  try {
    app::Gpu gpu = app::createGpu({.verbose = true});
    const topopt::Grid grid{2 * a.n, a.n, a.n};
    topopt::SolverParams params = app::solverParams(*sc);
    params.deferShow = false;  // (this tool reads phi() between updates)
    if (a.f16 >= 0) params.f16Krylov = a.f16 != 0;
    params.sparse = a.sparse > 0;  // the tools measure the plain solver unless asked otherwise
    params.coarseStart = 0;
    if (a.rings >= 0) params.sparseRings = a.rings;
    if (a.period > 0) params.sparsePeriod = a.period;
    if (a.voidTol >= 0) params.sparseVoidTol = a.voidTol;
    topopt::Solver solver(gpu.device, grid, params);
    solver.setScene(sc->supports);
    app::FootbridgeState fb;
    if (sc->footbridge) {
      fb.cfg = app::defaultFootbridgeConfig(grid.lx(), grid.lz());
      fb.rebuild(grid.ny);
      solver.setPrimitives(fb.prims, {.ribbonLoad = true, .totalF = fb.cfg.totalF});
    } else solver.setLoad(sc->load);
    solver.init();
    app::runUntilReady(gpu, solver);
    std::printf("%s %ux%ux%u, f16 work vectors %d, %.0f MiB of solver buffers\n", sc->key.c_str(), grid.nx, grid.ny, grid.nz, int(params.f16Krylov),
                double(solver.bufferBytes()) / 1048576.0);

    const uint32_t cap = 256;
    wgpu::QuerySetDescriptor qd;
    qd.type = wgpu::QueryType::Timestamp;
    qd.count = 2 * cap;
    wgpu::QuerySet qs = gpu.device.CreateQuerySet(&qd);
    wgpu::BufferDescriptor bd;
    bd.size = 16ull * cap;
    bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
    wgpu::Buffer resolve = gpu.device.CreateBuffer(&bd);
    std::vector<wgpu::PassTimestampWrites> writes(cap);
    for (uint32_t i = 0; i < cap; i++) { writes[i].querySet = qs; writes[i].beginningOfPassWriteIndex = 2 * i; writes[i].endOfPassWriteIndex = 2 * i + 1; }

    auto occupancy = [&](int u) {
      const std::vector<float> phi = gpu.readAs<float>(solver.phi(), 0, grid.cells());
      size_t mat = 0;
      double sum2 = 0, mn = 1e30, mx = -1e30;
      size_t tiny = 0, neg = 0;
      for (float v : phi) { mat += v > a.phiTol; sum2 += double(v) * v; mn = std::min<double>(mn, v); mx = std::max<double>(mx, v); tiny += v != 0 && std::fabs(v) <= a.phiTol; neg += v < 0; }
      std::printf("occupancy u=%4d: cells phi>%g %5.2f%%, mean phi^2 %5.2f%%, phi in [%.3g, %.3g], nonzero |phi|<=tol %5.2f%%, phi<0 %5.2f%% |", u, a.phiTol,
                  100.0 * double(mat) / double(phi.size()), 100 * sum2 / double(phi.size()), mn, mx, 100.0 * double(tiny) / double(phi.size()), 100.0 * double(neg) / double(phi.size()));
      for (uint32_t B : {4u, 8u, 16u}) {
        double occ, ring;
        brickStats(phi, grid, B, a.phiTol, occ, ring);
        std::printf(" %u^3: %5.1f%% / +ring %5.1f%%", B, 100 * occ, 100 * ring);
      }
      std::printf("\n");
      std::fflush(stdout);
    };

    int u = 0;
    const int last = std::max(a.until, a.at.empty() ? 0 : *std::max_element(a.at.begin(), a.at.end()));
    auto plain = [&](int count) {
      for (int k = 0; k < count; k++) {
        if (a.occupancy > 0 && u % a.occupancy == 0) occupancy(u);
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver.encodeStep(enc);
        submit(gpu, enc);
        app::settleDecisions(gpu, solver);
        u++;
        if (u % 16 == 0) gpu.waitIdle();
      }
    };
    std::vector<int> at = a.at;
    std::sort(at.begin(), at.end());
    for (int target : at) {
      plain(target - u);
      gpu.waitIdle();
      // R profiled updates; per kernel index the minimum over the updates of each kind
      std::vector<topopt::Solver::KernelSpan> spans;
      std::map<int, std::vector<double>> best;  // kind (0 gate closed, 1 open) -> ms per kernel
      std::map<int, int> count;
      std::map<int, double> bestTotal;
      for (int rep = 0; rep < a.reps; rep++) {
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        spans = solver.encodeStepPerKernel(enc, [&](size_t i) { return i < cap ? &writes[i] : nullptr; });
        const uint32_t n = uint32_t(std::min<size_t>(spans.size(), cap));
        enc.ResolveQuerySet(qs, 0, 2 * n, resolve, 0);
        submit(gpu, enc);
        u++;
        const auto t = gpu.readAs<int64_t>(resolve, 0, 2 * n);
        std::vector<double> ms(n);
        // gate closed: the gated kernels of the state phase (the second state step) ran
        double state2Ms = 0;
        for (uint32_t i = 0; i < n; i++) { ms[i] = double(t[2 * i + 1] - t[2 * i]) / 1e6; if (spans[i].phase == "state" && spans[i].gated) state2Ms += ms[i]; }
        const int kind = state2Ms > 2.0 * double(grid.cells()) / 33.5e6 ? 0 : 1;
        const double total = double(t[2 * n - 1] - t[0]) / 1e6;
        if (a.raw) {  // every update on its own: the kernels above the threshold, in order
          std::printf("update %d: %.2f ms |", u - 1, total);
          for (uint32_t i = 0; i < n; i++) if (ms[i] >= a.minMs) std::printf(" %s %.2f", spans[i].kernel.substr(0, spans[i].kernel.find(' ')).c_str(), ms[i]);
          std::printf("\n");
        }
        if (!count[kind]++) { best[kind] = ms; bestTotal[kind] = total; }
        else { for (uint32_t i = 0; i < n; i++) best[kind][i] = std::min(best[kind][i], ms[i]); bestTotal[kind] = std::min(bestTotal[kind], total); }
      }
      for (const auto& [kind, ms] : best) {
        std::printf("\n== %s %ux%ux%u, updates %d..%d, %s: %d of %d updates; whole update (first kernel start to last kernel end) min %.3f ms\n", sc->key.c_str(),
                    grid.nx, grid.ny, grid.nz, target, target + a.reps - 1, kind ? "design step (gate open)" : "no design step (gate closed)", count[kind], a.reps, bestTotal[kind]);
        std::printf("%-7s %-62s %8s %8s %7s\n", "phase", "kernel", "ms", "MB", "GB/s");
        double sum = 0;
        std::map<std::string, double> perPhase, perLevel;
        for (size_t i = 0; i < ms.size(); i++) {
          sum += ms[i]; perPhase[spans[i].phase] += ms[i];
          const size_t lp = spans[i].kernel.rfind("@L");
          perLevel[lp == std::string::npos ? "?" : spans[i].kernel.substr(lp + 1)] += ms[i];
          if (ms[i] < a.minMs) continue;
          const double mb = double(spans[i].boundBytes) / 1e6;
          std::printf("%-7s %-62s %8.3f %8.0f %7.0f%s\n", spans[i].phase.c_str(), spans[i].kernel.c_str(), ms[i], mb, mb / ms[i], spans[i].gated ? "  (gated)" : "");
        }
        std::printf("sum of kernels %.3f ms;", sum);
        for (const auto& [ph, v] : perPhase) std::printf("  %s %.3f", ph.c_str(), v);
        std::printf("  | by level:");
        for (const auto& [lv, v] : perLevel) std::printf("  %s %.3f", lv.c_str(), v);
        std::printf("\n");
      }
      std::fflush(stdout);
    }
    plain(last - u);
    if (a.occupancy > 0) occupancy(u);
    if (!a.dumpPhi.empty()) {
      const std::vector<float> phi = gpu.readAs<float>(solver.phi(), 0, grid.cells());
      app::writeFile(a.dumpPhi, phi.data(), phi.size() * 4);
    }
    const topopt::Stats st = app::readStats(gpu, solver);
    std::printf("\nafter %llu updates: J %.5f, material %.2f%%\n", (unsigned long long)st.iteration, st.J, 100 * st.volFrac);
    gpu.waitIdle();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
