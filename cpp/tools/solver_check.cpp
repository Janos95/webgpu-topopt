// Runs a scripted solver session and dumps or hashes fields: for the regression check (cpp/tests/check.sh, sessions in
// cpp/tests/cases), for the bit-for-bit comparison against the retired JavaScript solver
// (cpp/tools/migration/solver_compare.mjs writes the script, runs the same session in Node and compares) and for timing.
//   topopt_solver_check <case.txt> <outdir>
// case.txt, one command per line, executed in order:
//   grid nx ny nz            (first)                 param <name> <value>     (before init; gamma, loadPad, volPenalty, eps, ...)
//   prim ... / setprims ribbonLoad totalF            prescribed regions (see below), also to move them later
//   support x0 y0 z0 x1 y1 z1                        load cx cy cz w wz F     (wz < 0: not set; also moves the load later)
//   init                                             steps n
//   dump <name>      phi, scalar slots and displacement to <outdir>/<name>.{phi,S,v}
//   hash <name>      their fingerprints on stdout;  render W H studio|classic  fingerprint of a rendered image
//   shaders          WGSL of all pipelines created so far to <outdir>/shaders/
//   time n blocks    GPU time per update: `blocks` blocks of n updates each, timestamps around every block
//   stats            print the objective
#include "common/native.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s <case.txt> <outdir>\n", argv[0]); return 2; }
  const std::string out = argv[2];
  try {
    std::filesystem::create_directories(out);
    app::Gpu gpu = app::createGpu({.verbose = true});
    topopt::Grid grid;
    topopt::SolverParams params;
    std::vector<topopt::Support> supports;
    std::vector<topopt::Primitive> prims;
    std::unique_ptr<topopt::Solver> solver;
    auto need = [&]() -> topopt::Solver& {
      if (!solver) {
        solver = std::make_unique<topopt::Solver>(gpu.device, grid, params);
        solver->setScene(supports);
      }
      return *solver;
    };
    auto step = [&](int n) {
      for (int k = 0; k < n; k++) {
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver->encodeStep(enc);
        wgpu::CommandBuffer cb = enc.Finish();
        gpu.device.GetQueue().Submit(1, &cb);
        app::settleDecisions(gpu, *solver);
      }
    };
    std::ifstream in(argv[1]);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[1]);
    for (std::string line; std::getline(in, line);) {
      std::istringstream s(line);
      std::string cmd;
      if (!(s >> cmd) || cmd[0] == '#') continue;
      if (cmd == "grid") s >> grid.nx >> grid.ny >> grid.nz;
      else if (cmd == "param") {
        std::string k; double v; s >> k >> v;
        if (k == "gamma") params.gamma = v;
        else if (k == "loadPad") params.loadPad = int(v);
        else if (k == "volPenalty") params.volPenalty = v;
        else if (k == "eps") params.eps = v;
        else if (k == "nu") params.nu = v;
        else if (k == "e0") params.e0 = v;
        else if (k == "emin") params.emin = v;
        else if (k == "sdsTau") params.sdsTau = v;
        else if (k == "phi0") params.phi0 = v;
        else if (k == "f16Krylov") params.f16Krylov = v != 0;
        else if (k == "sparse") params.sparse = v != 0;
        else if (k == "sparseRings") params.sparseRings = int(v);
        else if (k == "sparsePeriod") params.sparsePeriod = int(v);
        else if (k == "sparseMaxActive") params.sparseMaxActive = v;
        else if (k == "sparseCalm") params.sparseCalm = v;
        else if (k == "coarseStart") params.coarseStart = int(v);
        else if (k == "gateEnergy") params.gateEnergy = v;
        else if (k == "coarseStart2") params.coarseStart2 = int(v);
        else if (k == "coarseOnMove") params.coarseOnMove = int(v);
        else if (k == "takeoverSharpen") params.takeoverSharpen = int(v);
        else if (k == "takeoverScale") params.takeoverScale = v != 0;
        else if (k == "coarseVoidStrip") params.coarseVoidStrip = v;
        else if (k == "guardedDispatch") params.guardedDispatch = v != 0;
        else if (k == "sparseStay") params.sparseStay = v;
        else if (k == "coarseAdaptTol") params.coarseAdaptTol = v;
        else if (k == "coarseAdaptMinStart") params.coarseAdaptMinStart = int(v);
        else if (k == "coarseAdaptMinMove") params.coarseAdaptMinMove = int(v);
        else if (k == "sparseCoarseMasks") params.sparseCoarseMasks = int(v);
        else if (k == "sparseBlurMask") params.sparseBlurMask = v != 0;
        else if (k == "gateOnMove") params.gateOnMove = v;
        else if (k == "sparseRebuildRatio") params.sparseRebuildRatio = v;
        else if (k == "stateEvery") params.stateEvery = int(v);
        else if (k == "stateSkipTol") params.stateSkipTol = v;
        else if (k == "voidMovesOnFullGrid") params.voidMovesOnFullGrid = v != 0;
        else if (k == "sparseRebuild") params.sparseRebuild = int(v);
        else throw std::runtime_error("unknown param " + k);
        if (solver) solver->setParams(params);
      } else if (cmd == "support") {
        topopt::Support sp;
        for (double& v : sp.rect) s >> v;
        supports.push_back(sp);
      } else if (cmd == "load") {
        topopt::Load ld;
        s >> ld.cx >> ld.cy >> ld.cz >> ld.w >> ld.wz >> ld.F;
        need().setLoad(ld);
      } else if (cmd == "prim") {  // kind role ax ay az bx by bz r t flags headroom headroomWidthFrac
        topopt::Primitive pr;
        uint32_t kind, role;
        s >> kind >> role >> pr.a[0] >> pr.a[1] >> pr.a[2] >> pr.b[0] >> pr.b[1] >> pr.b[2] >> pr.r >> pr.t >> pr.flags >> pr.headroom >> pr.headroomWidthFrac;
        pr.kind = topopt::Primitive::Kind(kind); pr.role = topopt::Primitive::Role(role);
        prims.push_back(pr);
      } else if (cmd == "setprims") {  // ribbonLoad totalF: applies the prim lines since the last setprims
        int ribbon = 1; double totalF = 1;
        s >> ribbon >> totalF;
        need().setPrimitives(prims, {.ribbonLoad = ribbon != 0, .totalF = totalF});
        prims.clear();
      } else if (cmd == "init") {
        need().init();
        app::runUntilReady(gpu, *solver);
        std::printf("init: reference compliance %.9g, %d levels, %.1f MiB of buffers\n", solver->referenceCompliance(), solver->levels(),
                    double(solver->bufferBytes()) / 1048576.0);
      } else if (cmd == "steps") {
        int n = 0; s >> n;
        step(n);
      } else if (cmd == "dump") {
        std::string name; s >> name;
        const auto phi = gpu.read(solver->phi(), 0, grid.cells() * 4);
        const auto S = gpu.read(solver->scalarSlots(), 0, 4096 * 4);
        const auto v = gpu.read(solver->displacement(), 0, solver->displacementFloats() * 4);
        app::writeFile(out + "/" + name + ".phi", phi.data(), phi.size());
        app::writeFile(out + "/" + name + ".S", S.data(), S.size());
        app::writeFile(out + "/" + name + ".v", v.data(), v.size());
      } else if (cmd == "hash") {  // fingerprints instead of files (cpp/tests/check.sh compares them with stored ones)
        std::string name; s >> name;
        const auto phi = gpu.read(solver->phi(), 0, grid.cells() * 4);
        const auto S = gpu.read(solver->scalarSlots(), 0, 4096 * 4);
        const auto v = gpu.read(solver->displacement(), 0, solver->displacementFloats() * 4);
        std::printf("hash %s phi %016llx slots %016llx displacement %016llx\n", name.c_str(), (unsigned long long)app::fnv1a(phi.data(), phi.size()),
                    (unsigned long long)app::fnv1a(S.data(), S.size()), (unsigned long long)app::fnv1a(v.data(), v.size()));
      } else if (cmd == "render") {  // render W H studio|classic: fingerprint of the image of the current design
        topopt::RendererOptions ro;
        std::string look;
        s >> ro.width >> ro.height >> look;
        if (look == "classic") ro.look = topopt::RendererOptions::Look::Classic;
        topopt::Renderer R(gpu.device, grid, solver->phi(), ro);
        topopt::Camera cam;
        cam.az = 0.75; cam.el = 0.36; cam.dist = 3.4; cam.fov = 32;
        topopt::ViewExtras extras;
        extras.clearBox = topopt::ViewExtras::Box{{0.6, 0.1, 0.2}, {1.2, 0.6, 0.8}, false};
        R.setView(cam, {0.5, 0.9, 0.5, 0.3, 0.3, 1}, supports, extras);
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        R.encode(enc);
        wgpu::CommandBuffer cb = enc.Finish();
        gpu.device.GetQueue().Submit(1, &cb);
        const auto px = gpu.read(R.output(), 0, uint64_t(ro.width) * ro.height * 4);
        std::printf("hash render %ux%u %s %016llx\n", ro.width, ro.height, look.c_str(), (unsigned long long)app::fnv1a(px.data(), px.size()));
      } else if (cmd == "shaders") {
        std::filesystem::create_directories(out + "/shaders");
        int i = 0;
        for (const auto& sh : solver->shaderSources()) {
          char num[16]; std::snprintf(num, sizeof num, "%03d_", i++);
          std::ofstream f(out + "/shaders/" + num + sh.name + ".wgsl", std::ios::binary);
          f << sh.code;
        }
      } else if (cmd == "stats") {
        const topopt::Stats st = app::readStats(gpu, *solver);
        std::printf("update %llu: J %.6f  C %.6f  vol %.6f  per %.6f  volFrac %.4f  res %.3e\n", (unsigned long long)st.iteration, st.J, st.C, st.vol,
                    st.per, st.volFrac, st.res);
        if (params.sparse)
          std::printf("sparse updates %llu, dense updates %llu, active tiles %.1f%%\n", (unsigned long long)st.sparseUpdates, (unsigned long long)st.denseUpdates,
                      100 * st.activeFraction);
      } else if (cmd == "slots") {  // print scalar slots: slots i j k ...
        const std::vector<float> Sv = gpu.readAs<float>(solver->scalarSlots(), 0, 4096);
        std::printf("slots");
        int i2;
        while (s >> i2) std::printf("  [%d] %.6g", i2, double(Sv[size_t(i2)]));
        std::printf("\n");
      } else if (cmd == "time") {
        int n = 1, blocks = 10; s >> n >> blocks;
        app::GpuTimer timer(gpu, 1);
        if (!timer.available()) throw std::runtime_error("timestamp-query is not available");
        std::vector<double> ms;
        for (int b = 0; b < blocks; b++) {
          wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
          timer.begin(enc);
          for (int k = 0; k < n; k++) solver->encodeStep(enc);
          timer.end(enc);
          timer.resolve(enc);
          wgpu::CommandBuffer cb = enc.Finish();
          gpu.device.GetQueue().Submit(1, &cb);
          ms.push_back(timer.readMs()[0] / n);
        }
        std::sort(ms.begin(), ms.end());
        std::printf("time: %d blocks of %d updates at update %llu: min %.3f ms/update, median %.3f, max %.3f\n", blocks, n,
                    (unsigned long long)solver->iteration(), ms.front(), ms[ms.size() / 2], ms.back());
      } else throw std::runtime_error("unknown command " + cmd);
    }
    if (solver) gpu.waitIdle();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
