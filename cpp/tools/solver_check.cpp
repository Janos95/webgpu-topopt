// Runs a scripted solver session and dumps fields, for the bit-for-bit comparison against the JavaScript solver
// (scratch/fable/cpp/solver_compare.mjs writes the script, runs the same session in Node and compares) and for timing.
//   topopt_solver_check <case.txt> <outdir>
// case.txt, one command per line, executed in order:
//   grid nx ny nz            (first)                 param <name> <value>     (before init; gamma, loadPad, volPenalty, eps, ...)
//   support x0 y0 z0 x1 y1 z1                        load cx cy cz w wz F     (wz < 0: not set; also moves the load later)
//   init                                             steps n
//   dump <name>      phi, scalar slots and displacement to <outdir>/<name>.{phi,S,v}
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
