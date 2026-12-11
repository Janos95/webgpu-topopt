// Headless frontend: runs the optimizer without a window, for benchmarks, stills and videos.
//
//   topopt_headless --scene deck --n 256 --updates 600 --bench
//   topopt_headless --scene base --n 128 --updates 300 --png out.png
//   topopt_headless --scene deck --n 256 --updates 1000 --drag 450:462:0.5 --video morph.mp4 --realtime --timing-runs 2
//
// Video: one frame per update goes to ffmpeg as raw RGBA. With --realtime every frame is held for
// max(1 / fps, GPU time of its update + render), so the video plays at the speed this GPU runs the page's loop;
// the GPU time comes from timestamp queries and excludes the readback of the frame. --timing-runs R repeats the
// session R more times without readback and takes the per-frame minimum (other users of the GPU only add time; the
// solver is deterministic, so every run does the same work).
#include "common/native.h"
#include "common/scenes.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace {

struct Args {
  std::string scene = "base", png, video, ffmpeg = "ffmpeg", look = "studio";
  topopt::Grid grid{256, 128, 128};
  int updates = 300, statsEvery = 0, fps = 60, timingRuns = 0, benchBlock = 5;
  uint32_t width = 1280, height = 720;
  bool bench = false, realtime = false, orbit = false, profile = false;
  double gamma = -1, volPenalty = -1, eps = -1;
  int loadPad = -1;
  int dragFrom = -1, dragTo = -1;
  double dragCy = 0.5;
};

[[noreturn]] void usage(const char* msg = nullptr) {
  if (msg) std::fprintf(stderr, "error: %s\n\n", msg);
  std::fprintf(stderr,
               "usage: topopt_headless [options]\n"
               "  --scene base|corners|deck|footbridge   demo scene (default base)\n"
               "  --n N                         grid 2N x N x N (default 128)   --grid NX,NY,NZ\n"
               "  --updates U                   optimizer updates to run (default 300)\n"
               "  --gamma G --volpenalty V --eps E --loadpad P   override the scene's parameters\n"
               "  --drag U0:U1:CY               move the load to height CY between updates U0 and U1 (one step per update)\n"
               "  --stats K                     print the objective every K updates\n"
               "  --bench [--block B]           GPU ms per update from timestamp queries, blocks of B updates (default 5)\n"
               "  --profile                     GPU ms per solver phase and renderer stage at the end\n"
               "  --sparse 0|1                  sparse updates while the state is calm (default 1)\n"
               "  --coarse-start N              the first N updates at half the resolution (default 200; 0: off)\n"
               "  --coarse-move N               N updates at half the resolution after a move of the controls (default 100; 0: off)\n"
               "  --gate G                      relative energy error of the state below which the design moves (default 1e-2)\n"
               "  --png FILE                    still of the final design\n"
               "  --video FILE [--fps F] [--realtime] [--timing-runs R] [--orbit] [--ffmpeg PATH]\n"
               "  --size WxH                    image size (default 1280x720)   --look studio|classic\n");
  std::exit(2);
}

Args parse(int argc, char** argv) {
  Args a;
  auto next = [&](int& i) -> const char* { if (i + 1 >= argc) usage("missing value"); return argv[++i]; };
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    if (k == "--scene") a.scene = next(i);
    else if (k == "--n") { const uint32_t n = uint32_t(std::atoi(next(i))); a.grid = {2 * n, n, n}; }
    else if (k == "--grid") { if (std::sscanf(next(i), "%u,%u,%u", &a.grid.nx, &a.grid.ny, &a.grid.nz) != 3) usage("--grid NX,NY,NZ"); }
    else if (k == "--updates") a.updates = std::atoi(next(i));
    else if (k == "--gamma") a.gamma = std::atof(next(i));
    else if (k == "--volpenalty") a.volPenalty = std::atof(next(i));
    else if (k == "--eps") a.eps = std::atof(next(i));
    else if (k == "--loadpad") a.loadPad = std::atoi(next(i));
    else if (k == "--drag") { if (std::sscanf(next(i), "%d:%d:%lf", &a.dragFrom, &a.dragTo, &a.dragCy) != 3) usage("--drag U0:U1:CY"); }
    else if (k == "--stats") a.statsEvery = std::atoi(next(i));
    else if (k == "--bench") a.bench = true;
    else if (k == "--block") a.benchBlock = std::max(1, std::atoi(next(i)));
    else if (k == "--profile") a.profile = true;
    else if (k == "--sparse") app::demoOptions().sparse = std::atoi(next(i)) != 0;
    else if (k == "--coarse-start") { app::demoOptions().coarseStart = std::atoi(next(i)); app::demoOptions().coarseStart2 = std::min(app::demoOptions().coarseStart2, app::demoOptions().coarseStart); }
    else if (k == "--coarse-move") app::demoOptions().coarseOnMove = std::atoi(next(i));
    else if (k == "--gate") { const double gate = std::atof(next(i)); if (gate > 0) app::demoOptions().gateEnergy = gate; }
    else if (k == "--png") a.png = next(i);
    else if (k == "--video") a.video = next(i);
    else if (k == "--fps") a.fps = std::atoi(next(i));
    else if (k == "--realtime") a.realtime = true;
    else if (k == "--timing-runs") a.timingRuns = std::atoi(next(i));
    else if (k == "--orbit") a.orbit = true;
    else if (k == "--ffmpeg") a.ffmpeg = next(i);
    else if (k == "--size") { if (std::sscanf(next(i), "%ux%u", &a.width, &a.height) != 2) usage("--size WxH"); }
    else if (k == "--look") a.look = next(i);
    else if (k == "--help" || k == "-h") usage();
    else usage(("unknown option " + k).c_str());
  }
  return a;
}

void submit(const app::Gpu& gpu, const wgpu::CommandEncoder& enc) {
  wgpu::CommandBuffer cb = enc.Finish();
  gpu.device.GetQueue().Submit(1, &cb);
}

// timestamps of named passes: one query pair per name, summed over repeated names
struct PassProfiler {
  const app::Gpu& gpu;
  wgpu::QuerySet qs;
  wgpu::Buffer resolve;
  std::vector<std::string> names;
  std::vector<std::unique_ptr<wgpu::PassTimestampWrites>> writes;
  uint32_t cap;
  PassProfiler(const app::Gpu& g, uint32_t maxPasses) : gpu(g), cap(maxPasses) {
    wgpu::QuerySetDescriptor qd;
    qd.type = wgpu::QueryType::Timestamp;
    qd.count = 2 * cap;
    qs = gpu.device.CreateQuerySet(&qd);
    wgpu::BufferDescriptor bd;
    bd.size = 16ull * cap;
    bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
    resolve = gpu.device.CreateBuffer(&bd);
  }
  topopt::PassTimestamps hook() {
    return [this](const char* stage) -> const wgpu::PassTimestampWrites* {
      if (names.size() >= cap) return nullptr;
      auto w = std::make_unique<wgpu::PassTimestampWrites>();
      w->querySet = qs;
      w->beginningOfPassWriteIndex = uint32_t(2 * names.size());
      w->endOfPassWriteIndex = uint32_t(2 * names.size() + 1);
      names.emplace_back(stage);
      writes.push_back(std::move(w));
      return writes.back().get();
    };
  }
  // call after encoding; returns ms per pass name (in first-use order) after the submit
  std::vector<std::pair<std::string, double>> finish(const wgpu::CommandEncoder& enc) {
    const uint32_t n = uint32_t(names.size());
    enc.ResolveQuerySet(qs, 0, 2 * n, resolve, 0);
    submit(gpu, enc);
    const auto t = gpu.readAs<int64_t>(resolve, 0, 2 * n);
    std::vector<std::pair<std::string, double>> out;
    for (uint32_t i = 0; i < n; i++) {
      const double ms = double(t[2 * i + 1] - t[2 * i]) / 1e6;
      auto it = std::find_if(out.begin(), out.end(), [&](const auto& e) { return e.first == names[i]; });
      if (it == out.end()) out.emplace_back(names[i], ms); else it->second += ms;
    }
    names.clear(); writes.clear();
    return out;
  }
};

}  // namespace

int main(int argc, char** argv) {
  const Args a = parse(argc, argv);
  const app::Scene* sc = app::findScene(a.scene);
  if (!sc) usage("unknown scene");
  try {
    app::Gpu gpu = app::createGpu({.verbose = true});
    topopt::SolverParams params = app::solverParams(*sc);
    if (a.gamma >= 0) params.gamma = a.gamma;
    if (a.loadPad >= 0) params.loadPad = a.loadPad;
    if (a.volPenalty >= 0) params.volPenalty = a.volPenalty;
    if (a.eps >= 0) params.eps = a.eps;
    topopt::Solver solver(gpu.device, a.grid, params);
    solver.setScene(sc->supports);
    app::FootbridgeState fb;  // the footbridge scene: deck along a spline, distributed load, clearance box
    if (sc->footbridge) { fb.cfg = app::defaultFootbridgeConfig(a.grid.lx(), a.grid.lz()); fb.rebuild(a.grid.ny); }
    const topopt::ViewExtras extras = sc->footbridge ? fb.viewExtras(false) : topopt::ViewExtras{};

    const bool wantImage = !a.png.empty() || !a.video.empty() || a.profile;
    topopt::RendererOptions ro;
    ro.width = a.width; ro.height = a.height;
    ro.look = a.look == "classic" ? topopt::RendererOptions::Look::Classic : topopt::RendererOptions::Look::Studio;
    std::unique_ptr<topopt::Renderer> renderer;
    wgpu::Texture target;
    wgpu::TextureView targetView;
    if (wantImage) {
      renderer = std::make_unique<topopt::Renderer>(gpu.device, a.grid, solver.phi(), ro);
      wgpu::TextureDescriptor td;
      td.size = {a.width, a.height, 1};
      td.format = wgpu::TextureFormat::RGBA8Unorm;
      td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
      target = gpu.device.CreateTexture(&td);
      targetView = target.CreateView();
    }
    const topopt::Camera cam = sc->cam;
    app::GpuTimer timer(gpu, 1);
    if ((a.bench || a.realtime) && !timer.available()) throw std::runtime_error("this device has no timestamp queries (needed for --bench / --realtime)");

    // One session: init, then `updates` updates with the scripted drag. onFrame(u, load, encoder) may add passes to
    // the update's encoder (rendering); afterFrame(u, ms) runs after the submit.
    auto loadAt = [&](int u) {
      topopt::Load ld = sc->load;
      if (a.dragFrom >= 0 && u >= a.dragFrom) {
        const double t = a.dragTo > a.dragFrom ? std::min(1.0, double(u - a.dragFrom) / (a.dragTo - a.dragFrom)) : 1.0;
        ld.cy = sc->load.cy + (a.dragCy - sc->load.cy) * t;
      }
      return ld;
    };
    auto camAt = [&](int u) {
      topopt::Camera c = cam;
      if (a.orbit) c.az = 0.45 + 0.75 * (0.5 - 0.5 * std::cos(3.141592653589793 * u / std::max(1, a.updates)));
      return c;
    };
    auto runSession = [&](bool render, const std::function<void(int, double)>& afterFrame) {
      if (sc->footbridge) solver.setPrimitives(fb.prims, {.ribbonLoad = true, .totalF = fb.cfg.totalF});
      else solver.setLoad(sc->load);
      solver.init();
      app::runUntilReady(gpu, solver);
      for (int u = 0; u < a.updates; u++) {
        const topopt::Load ld = loadAt(u);
        if (!sc->footbridge && a.dragFrom >= 0 && u >= a.dragFrom && u <= a.dragTo) solver.setLoad(ld);
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        timer.begin(enc);
        solver.encodeStep(enc);
        if (render) {
          solver.encodeShow(enc);
          renderer->setView(camAt(u), ld, sc->supports, extras);
          renderer->encodeTo(enc, targetView, wgpu::TextureFormat::RGBA8Unorm);
        }
        timer.end(enc);
        timer.resolve(enc);
        submit(gpu, enc);
        app::settleDecisions(gpu, solver);
        afterFrame(u, timer.available() ? timer.readMs()[0] : 0.0);
      }
    };

    if (!a.video.empty()) {
      // per-frame GPU time: minimum over the timing runs and the recording run
      std::vector<double> ms(size_t(a.updates), 1e30);
      for (int r = 0; r < (a.realtime ? a.timingRuns : 0); r++) {
        runSession(true, [&](int u, double m) { ms[size_t(u)] = std::min(ms[size_t(u)], m); });
        std::fprintf(stderr, "timing run %d of %d done\n", r + 1, a.timingRuns);
      }
      const std::string cmd = a.ffmpeg + " -y -loglevel error -f rawvideo -pix_fmt rgba -s " + std::to_string(a.width) + "x" + std::to_string(a.height) +
                              " -r " + std::to_string(a.fps) + " -i - -c:v libx264 -preset fast -crf 14 -pix_fmt yuv420p \"" + a.video + "\"";
      FILE* ff = popen(cmd.c_str(), "w");
      if (!ff) throw std::runtime_error("cannot start ffmpeg: " + cmd);
      const double frame = 1000.0 / a.fps;
      double tEnd = 0, tVid = 0;
      size_t written = 0;
      runSession(true, [&](int u, double m) {
        const auto px = gpu.readTexture(target, a.width, a.height);
        ms[size_t(u)] = std::min(ms[size_t(u)], m);
        tEnd += a.realtime ? std::max(frame, ms[size_t(u)]) : frame;
        while (tVid < tEnd) {
          if (std::fwrite(px.data(), 1, px.size(), ff) != px.size()) throw std::runtime_error("ffmpeg pipe closed");
          tVid += frame; written++;
        }
      });
      if (pclose(ff) != 0) throw std::runtime_error("ffmpeg failed");
      std::vector<double> sorted = ms;
      std::sort(sorted.begin(), sorted.end());
      std::printf("video %s: %d updates, %zu frames at %d fps = %.1f s%s; GPU ms per update + frame: min %.2f, median %.2f, max %.2f\n", a.video.c_str(),
                  a.updates, written, a.fps, double(written) / a.fps, a.realtime ? " (real time)" : "", sorted.front(), sorted[sorted.size() / 2], sorted.back());
    } else {
      std::vector<double> block;
      runSession(false, [&](int u, double m) {
        if (a.bench) {
          block.push_back(m);
          if (int(block.size()) == a.benchBlock * 10 || u == a.updates - 1) {
            // minimum over blocks of benchBlock consecutive updates, and the plain median
            double best = 1e30;
            for (size_t i = 0; i + size_t(a.benchBlock) <= block.size(); i += size_t(a.benchBlock)) {
              double s = 0;
              for (int k = 0; k < a.benchBlock; k++) s += block[i + size_t(k)];
              best = std::min(best, s / a.benchBlock);
            }
            std::vector<double> sorted = block;
            std::sort(sorted.begin(), sorted.end());
            std::printf("updates %4d-%4d: %.3f ms/update (best block of %d), median %.3f, max %.3f\n", u + 1 - int(block.size()), u, best, a.benchBlock,
                        sorted[sorted.size() / 2], sorted.back());
            block.clear();
          }
        }
        if (a.statsEvery > 0 && (u + 1) % a.statsEvery == 0) {
          const topopt::Stats st = app::readStats(gpu, solver);
          std::printf("update %4llu: J %.5f  compliance %.5f  volume %.5f  perimeter %.5f  material %.2f%%\n", (unsigned long long)st.iteration, st.J, st.C, st.vol,
                      st.per, 100 * st.volFrac);
        }
      });
    }
    const topopt::Stats st = app::readStats(gpu, solver);
    std::printf("%s %ux%ux%u after %llu updates: J %.5f, material %.2f%%, state residual %.2e, %.0f MiB of solver buffers\n", sc->key.c_str(), a.grid.nx,
                a.grid.ny, a.grid.nz, (unsigned long long)st.iteration, st.J, 100 * st.volFrac, st.res, double(solver.bufferBytes()) / 1048576.0);

    if (a.profile) {
      // GPU ms per pass: best of several single updates / frames
      std::map<std::string, double> best;
      std::vector<std::string> order;
      PassProfiler prof(gpu, 32);
      for (int rep = 0; rep < 12; rep++) {
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        solver.encodeStep(enc, prof.hook());
        solver.encodeShow(enc, prof.hook());
        renderer->setView(cam, loadAt(a.updates), sc->supports, extras);
        renderer->encodeTo(enc, targetView, wgpu::TextureFormat::RGBA8Unorm, true, prof.hook());
        for (const auto& [name, ms] : prof.finish(enc)) {
          if (!best.count(name)) { best[name] = ms; order.push_back(name); } else best[name] = std::min(best[name], ms);
        }
      }
      std::printf("GPU ms per pass (best of 12):");
      for (const auto& n : order) std::printf("  %s %.3f", n.c_str(), best[n]);
      std::printf("\n");
    }
    if (!a.png.empty()) {
      wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
      solver.encodeShow(enc);
      renderer->setView(camAt(a.updates), loadAt(a.updates), sc->supports, extras);
      renderer->encodeTo(enc, targetView, wgpu::TextureFormat::RGBA8Unorm);
      submit(gpu, enc);
      const auto px = gpu.readTexture(target, a.width, a.height);
      app::writePng(a.png, a.width, a.height, px.data());
      std::printf("wrote %s\n", a.png.c_str());
    }
    gpu.waitIdle();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
