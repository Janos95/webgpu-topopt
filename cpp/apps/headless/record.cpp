// Recorder for the footbridge choreography: a scripted session (the deck emerges, two control points of its spline
// are dragged, the clearance box is pushed under it, the camera orbits) rendered to a video that plays at the speed
// this GPU runs it.
//
//   topopt_record [--n 256] [--size 1920x1080] [--frames 950] [--timing-runs 2] [--out footbridge.mp4]
//                 [--ffmpeg PATH] [--label TEXT] [--per-update-only] [--stills] [--frame-hashes FILE]
//                 [--budget MS] [--k K]            the page's ?budget= (GPU ms per frame, default 14) and ?k= (a fixed
//                                                  number of updates per frame instead of the policy)
//                 [--sparse 0|1] [--coarse-start N] [--coarse-on-move N] [--gate G] [--gate-on-move G]
//                 [--coarse-view linear|blocks]
//                                                  the demos' solver options, as on the page (default: the page's)
//
// The recorder plays like the page. The solver has the footbridge scene's demo parameters (apps/common/scenes.h), and
// every recorded frame is one frame of the page's loop: the controls (if they moved), as many optimizer updates as
// the page's policy allows (apps/common/schedule.h: a budget of GPU time per frame over the measured cost of an
// update, separately for the full and for the half-resolution grid), and the studio render at full resolution. A
// frame is timed with GPU timestamp queries (start, after the controls, after the updates, after the render); the
// readback of the frame for the video is not counted.
// The first run of the session applies the policy to its own measurements (which reach it two frames late, as the
// page's do) and so fixes the number of updates of every frame. --timing-runs R runs that many sessions without
// readback before the recording; all runs after the first repeat the first one's updates per frame, so they do the
// same work (the solver is deterministic), and each frame is held for max(1/60 s, its minimum GPU time over all
// runs), with no cuts or speed-ups. The GPU has to be as busy as under the page for these times to mean the same:
// a recorder that waits for every frame's pixels lets the GPU clock down, so pin its clocks while recording
// (nvidia-smi -lgc / -lmc) or use --timing-runs, whose runs keep it busy.
// --frame-hashes needs --k: the policy depends on this GPU's timings, a fixed count does not.
// Outputs: <out> (H.264, with the label burnt in by ffmpeg's ass filter), <out>.perupdate.mkv (one video frame per
// frame of the loop, for frame-by-frame comparisons), <out>.json (per-frame timings, updates and objective), and
// with --stills eight PNG stills next to it.
#include "common/footbridge.h"
#include "common/native.h"
#include "common/overlay.h"
#include "common/scenes.h"
#include "common/schedule.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <chrono>
#include <functional>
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
  uint32_t n = 256, W = 1920, H = 1080;
  int frames = 950, timingRuns = 0;
  std::string out = "footbridge.mp4", ffmpeg = "ffmpeg", label;
  bool perUpdateOnly = false, stills = false;
  double budget = 14, k = -1;
  std::string frameHashes;  // write a fingerprint of every composited frame here instead of encoding a video
};

double clamp01(double x) { return std::max(0.0, std::min(1.0, x)); }
double ease(double t) { const double c = clamp01(t); return c * c * (3 - 2 * c); }
double easeQuint(double t) { const double c = clamp01(t); return c * c * c * (c * (c * 6 - 15) + 10); }
double lerp(double a, double b, double t) { return a + (b - a) * t; }
Vec3 lerp3(const Vec3& a, const Vec3& b, double t) { return {lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)}; }

struct FrameState {
  std::vector<Vec3> points;
  app::ClearBox clearBox;
  bool ctrlChanged = false;
  topopt::Camera cam;
  double uiAlpha = 1;
  std::optional<app::OverlayCursor> cursor;
  int activeHandle = -1, hoverHandle = -1;
  bool activeBox = false, hoverBox = false;
};

// The choreography, a function of the frame index alone:
//   0..229    the straight bridge emerges and branches (the cursor glides to the second control point from 190)
//   230..284  that point is dragged sideways;  288..359 the structure follows (cursor glides to the fourth point)
//   360..414  the fourth point is dragged the other way (S-curve);  418..529 re-branching (cursor glides to the box)
//   530..584  the clearance box is pushed under the deck;  588..729 the supports part around it (the UI fades from 695)
//   730..     orbit to the final view
struct Choreography {
  app::FootbridgeConfig cfg;
  int total;
  double W, H;
  std::vector<Vec3> ptsStraight, ptsAfterP1, ptsSCurve;
  app::ClearBox boxStart, boxEnd;
  topopt::Camera camStart;

  Choreography(int totalFrames, double w, double h) : cfg(app::defaultFootbridgeConfig(2, 1)), total(totalFrames), W(w), H(h) {
    const double y0 = cfg.points[0][1];
    ptsStraight = cfg.points;
    ptsAfterP1 = ptsStraight; ptsAfterP1[1] = {0.50, y0, 0.28};
    ptsSCurve = ptsAfterP1; ptsSCurve[3] = {1.50, y0, 0.72};
    boxStart = cfg.clearBox; boxStart.cz = 1.44;
    boxEnd = cfg.clearBox; boxEnd.cz = 0.50;
    camStart.az = 0.56; camStart.el = 0.27; camStart.dist = 4.08; camStart.fov = 32;
    camStart.target = Vec3{1.00, 0.42, 0.58};
  }
  static std::vector<Vec3> lerpPts(const std::vector<Vec3>& a, const std::vector<Vec3>& b, double t) {
    std::vector<Vec3> o;
    for (size_t i = 0; i < a.size(); i++) o.push_back(lerp3(a[i], b[i], t));
    return o;
  }
  FrameState at(int f) const {
    FrameState st;
    st.points = ptsStraight;
    st.clearBox = boxStart;
    if (f >= 230 && f <= 284) { st.points = lerpPts(ptsStraight, ptsAfterP1, ease((f - 230) / 54.0)); st.ctrlChanged = true; }
    else if (f > 284 && f < 360) st.points = ptsAfterP1;
    else if (f >= 360 && f <= 414) { st.points = lerpPts(ptsAfterP1, ptsSCurve, ease((f - 360) / 54.0)); st.ctrlChanged = true; }
    else if (f > 414) st.points = ptsSCurve;
    if (f >= 530 && f <= 584) { st.clearBox.cz = lerp(boxStart.cz, boxEnd.cz, ease((f - 530) / 54.0)); st.ctrlChanged = true; }
    else if (f > 584) st.clearBox = boxEnd;

    st.cam = camStart;
    if (f >= 730) {  // the move ends 25 frames before the end, so the video closes on a still view
      const double u = easeQuint((f - 730) / double(std::max(1, total - 25 - 730)));
      st.cam.az = lerp(camStart.az, -0.56, u);
      st.cam.el = lerp(camStart.el, 0.24, u) - 0.04 * std::sin(3.141592653589793 * u);
      st.cam.dist = lerp(camStart.dist, 3.50, u);
      st.cam.target = lerp3(*camStart.target, {1.00, 0.47, 0.50}, u);
    }
    if (f < 40) st.uiAlpha = 0.0;
    else if (f < 75) st.uiAlpha = ease((f - 40) / 35.0);
    else if (f >= 695 && f < 730) st.uiAlpha = 1 - ease((f - 695) / 35.0);
    else if (f >= 730) st.uiAlpha = 0.0;

    const app::OverlayBasis B = app::overlayBasis(st.cam, W, H);
    Vec3 p1s{}, p3s{}, bxs{};
    app::overlayProject(B, st.points[1], p1s);
    app::overlayProject(B, st.points[3], p3s);
    app::overlayProject(B, {st.clearBox.cx, st.clearBox.cy, st.clearBox.cz}, bxs);
    using P = std::array<double, 2>;
    const P entryPt{W * 0.22, H * 0.16}, restAfterP1{p1s[0] + W * 0.04, p1s[1] + H * 0.05}, restAfterP3{p3s[0] + W * 0.05, p3s[1] + H * 0.06},
        exitPt{bxs[0] + W * 0.14, bxs[1] + H * 0.12}, P1{p1s[0], p1s[1]}, P3{p3s[0], p3s[1]}, BX{bxs[0], bxs[1]};
    auto cur = [&](const P& a, const P& b, double t, bool grabbing, double alpha) {
      app::OverlayCursor c;
      c.x = lerp(a[0], b[0], t); c.y = lerp(a[1], b[1], t); c.grabbing = grabbing; c.alpha = alpha;
      st.cursor = c;
    };
    if (f >= 190 && f < 230) { cur(entryPt, P1, ease((f - 190) / 34.0), false, ease((f - 190) / 14.0)); if (f >= 220) st.hoverHandle = 1; }
    else if (f >= 230 && f <= 287) { st.cursor = app::OverlayCursor{p1s[0], p1s[1], true, 1.0}; st.activeHandle = 1; }
    else if (f >= 288 && f < 318) cur(P1, restAfterP1, ease((f - 288) / 22.0), false, 1.0);
    else if (f >= 318 && f < 360) { cur(restAfterP1, P3, ease((f - 318) / 36.0), false, 1.0); if (f >= 350) st.hoverHandle = 3; }
    else if (f >= 360 && f <= 417) { st.cursor = app::OverlayCursor{p3s[0], p3s[1], true, 1.0}; st.activeHandle = 3; }
    else if (f >= 418 && f < 485) cur(P3, restAfterP3, ease((f - 418) / 24.0), false, 1.0);
    else if (f >= 485 && f < 530) { cur(restAfterP3, BX, ease((f - 485) / 38.0), false, 1.0); if (f >= 520) st.hoverBox = true; }
    else if (f >= 530 && f <= 587) { st.cursor = app::OverlayCursor{bxs[0], bxs[1], true, 1.0}; st.activeBox = true; }
    else if (f >= 588 && f < 650) cur(BX, exitPt, ease((f - 588) / 38.0), false, f < 616 ? 1.0 : 1 - ease((f - 616) / 34.0));
    return st;
  }
};

struct FrameTiming { double ms = 0, ctrlMs = 0, stepMs = 0, renderMs = 0; uint32_t k = 0; int grid = 0; };

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
    if (k == "--n") a.n = uint32_t(std::atoi(next()));
    else if (k == "--size") std::sscanf(next(), "%ux%u", &a.W, &a.H);
    else if (k == "--frames") a.frames = std::atoi(next());
    else if (k == "--timing-runs") a.timingRuns = std::atoi(next());
    else if (k == "--out") a.out = next();
    else if (k == "--ffmpeg") a.ffmpeg = next();
    else if (k == "--label") a.label = next();
    else if (k == "--per-update-only") a.perUpdateOnly = true;
    else if (k == "--stills") a.stills = true;
    else if (k == "--budget") a.budget = std::atof(next());
    else if (k == "--k") a.k = std::max(0.1, std::min(16.0, std::atof(next())));
    else if (k == "--sparse") app::demoOptions().sparse = std::atoi(next()) != 0;
    else if (k == "--coarse-start") { app::demoOptions().coarseStart = std::atoi(next()); app::demoOptions().coarseStart2 = std::min(app::demoOptions().coarseStart2, app::demoOptions().coarseStart); }
    else if (k == "--coarse-on-move") app::demoOptions().coarseOnMove = std::atoi(next());
    else if (k == "--coarse-view") app::demoOptions().coarseShowLinear = std::string(next()) != "blocks";
    else if (k == "--gate") app::demoOptions().gateEnergy = std::atof(next());
    else if (k == "--gate-on-move") app::demoOptions().gateOnMove = std::atof(next());
    else if (k == "--frame-hashes") a.frameHashes = next();
    else { std::fprintf(stderr, "usage: topopt_record [--n N] [--size WxH] [--frames F] [--timing-runs R] [--out FILE.mp4] [--ffmpeg PATH] [--label TEXT] [--per-update-only] [--stills] [--frame-hashes FILE] [--budget MS] [--k K] [--sparse 0|1] [--coarse-start N] [--coarse-on-move N] [--gate G] [--gate-on-move G] [--coarse-view linear|blocks]\n"); return 2; }
  }
  try {
    if (!a.frameHashes.empty() && a.k <= 0) throw std::runtime_error("--frame-hashes needs --k (a fixed number of updates per frame): the page's policy depends on this GPU's timings");
    const topopt::Grid grid{2 * a.n, a.n, a.n};
    const uint32_t W = a.W, H = a.H;
    const int FPS = 60;
    const double FRAME = 1000.0 / FPS;
    const Choreography ch(a.frames, W, H);
    const app::FootbridgeConfig& cfg = ch.cfg;
    app::Gpu gpu = app::createGpu({.verbose = true});
    if (!gpu.timestamps) throw std::runtime_error("this device has no timestamp queries");

    // the page's solver for the footbridge scene (f32 work vectors in the state solver: thin loaded plates stall the
    // f16 iteration)
    const app::Scene* scene = app::findScene("footbridge");
    if (!scene) throw std::logic_error("no footbridge scene");
    topopt::Solver solver(gpu.device, grid, app::solverParams(*scene));
    solver.setScene(cfg.supports);
    auto primsFor = [&](const FrameState& st) {
      app::FootbridgeConfig c = cfg;
      c.points = st.points; c.clearBox = st.clearBox;
      return app::buildFootbridgePrimitives(c, a.n);
    };
    topopt::RendererOptions ro;
    ro.width = W; ro.height = H;
    topopt::Renderer renderer(gpu.device, grid, solver.phi(), ro);
    wgpu::TextureDescriptor td;
    td.size = {W, H, 1};
    td.format = wgpu::TextureFormat::RGBA8Unorm;
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc;
    const wgpu::Texture target = gpu.device.CreateTexture(&td);
    const wgpu::TextureView targetView = target.CreateView();

    // four timestamps per frame: start, after the controls, after the updates, after the render
    wgpu::QuerySetDescriptor qd;
    qd.type = wgpu::QueryType::Timestamp; qd.count = 4;
    const wgpu::QuerySet qs = gpu.device.CreateQuerySet(&qd);
    wgpu::BufferDescriptor qbd;
    qbd.size = 32; qbd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
    const wgpu::Buffer qResolve = gpu.device.CreateBuffer(&qbd);
    auto stamp = [&](const wgpu::CommandEncoder& enc, uint32_t idx) {
      wgpu::PassTimestampWrites tw;
      tw.querySet = qs;
      if (idx == 0) tw.beginningOfPassWriteIndex = 0; else tw.endOfPassWriteIndex = idx;
      wgpu::ComputePassDescriptor d;
      d.timestampWrites = &tw;
      enc.BeginComputePass(&d).End();
    };

    // One run of the session; perFrame(f, state, built, timing) is called after each frame's submit. The first run
    // lets the page's policy decide every frame's number of updates and notes them in `schedule`; later runs repeat
    // them.
    std::vector<uint32_t> schedule;
    auto run = [&](const std::function<void(int, const FrameState&, const app::FootbridgePrimitives&, const FrameTiming&)>& perFrame) {
      const auto t0 = std::chrono::steady_clock::now();
      solver.setPrimitives(primsFor(ch.at(0)).prims, {.ribbonLoad = true, .totalF = cfg.totalF});
      solver.init();
      app::runUntilReady(gpu, solver);
      std::fprintf(stderr, "initialized %ux%ux%u at %ux%u in %.2f s\n", grid.nx, grid.ny, grid.nz, W, H,
                   std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      const bool live = schedule.empty();
      app::UpdateScheduler sched;
      sched.setTarget(a.budget);
      sched.setManual(a.k);
      struct Measured { double ms; uint32_t k; int grid; };
      std::deque<Measured> arriving;  // a frame's GPU time reaches the policy two frames later, as on the page
      double tNow = 0, winT0 = 0;     // the session's clock: every frame takes max(1/60 s, its GPU time)
      int winFrames = 0;
      if (live) schedule.assign(size_t(a.frames), 0);
      for (int f = 0; f < a.frames; f++) {
        const FrameState st = ch.at(f);
        const app::FootbridgePrimitives built = primsFor(st);
        if (live && arriving.size() >= 2) { sched.measured(arriving.front().ms, arriving.front().k, arriving.front().grid); arriving.pop_front(); }
        const bool coarseNow = solver.onCoarseGrid();
        uint32_t kUsed = live ? sched.beginFrame(coarseNow, true) : schedule[size_t(f)];
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        stamp(enc, 0);
        if (st.ctrlChanged) {
          solver.setPrimitives(built.prims, {.ribbonLoad = true, .totalF = cfg.totalF});
          solver.encodeControls(enc);
        }
        stamp(enc, 1);
        const int frameGrid = app::encodeUpdates(solver, enc, coarseNow, kUsed);
        if (live) schedule[size_t(f)] = kUsed;
        solver.encodeShow(enc);
        stamp(enc, 2);
        topopt::ViewExtras extras;
        extras.loadArrows = false;
        extras.clearBox = topopt::ViewExtras::Box{st.clearBox.lo(), st.clearBox.hi(), st.activeBox || st.hoverBox};
        renderer.setView(st.cam, {}, cfg.supports, extras);
        renderer.encodeTo(enc, targetView, wgpu::TextureFormat::RGBA8Unorm, true);
        stamp(enc, 3);
        enc.ResolveQuerySet(qs, 0, 4, qResolve, 0);
        wgpu::CommandBuffer cb = enc.Finish();
        gpu.device.GetQueue().Submit(1, &cb);
        app::settleDecisions(gpu, solver);  // (the frames must come out the same in every run)
        const std::vector<int64_t> t = gpu.readAs<int64_t>(qResolve, 0, 4);
        FrameTiming tm;
        tm.ctrlMs = st.ctrlChanged ? double(t[1] - t[0]) / 1e6 : 0;
        tm.stepMs = double(t[2] - t[1]) / 1e6;
        tm.renderMs = double(t[3] - t[2]) / 1e6;
        tm.ms = double(t[3] - t[0]) / 1e6;
        tm.k = kUsed; tm.grid = frameGrid;
        if (live) {
          arriving.push_back({tm.ms, kUsed, frameGrid});
          tNow += std::max(FRAME, tm.ms);
          winFrames++;
          if (tNow - winT0 > 500) {  // the budget shrinks when frames get dropped and grows back otherwise
            sched.window(winFrames * 1000.0 / (tNow - winT0), FPS, tNow > 1500);
            winFrames = 0; winT0 = tNow;
          }
        }
        perFrame(f, st, built, tm);
      }
    };

    std::vector<FrameTiming> best(size_t(a.frames), FrameTiming{1e30, 1e30, 1e30, 1e30});
    auto keepMin = [&](int f, const FrameTiming& tm) {
      FrameTiming& b = best[size_t(f)];
      b.ms = std::min(b.ms, tm.ms); b.stepMs = std::min(b.stepMs, tm.stepMs); b.renderMs = std::min(b.renderMs, tm.renderMs);
      b.ctrlMs = std::min(b.ctrlMs, tm.ctrlMs);
      b.k = tm.k; b.grid = tm.grid;
    };
    for (int r = 0; r < a.timingRuns; r++) {
      run([&](int f, const FrameState&, const app::FootbridgePrimitives&, const FrameTiming& tm) { keepMin(f, tm); });
      std::fprintf(stderr, "timing run %d of %d done\n", r + 1, a.timingRuns);
    }

    // the recording run
    const std::string size = std::to_string(W) + "x" + std::to_string(H);
    const std::string rawIn = " -y -loglevel error -f rawvideo -pix_fmt rgba -s " + size + " -r " + std::to_string(FPS) + " -i - ";
    const std::string perUpdate = a.out + ".perupdate.mkv";
    const bool hashOnly = !a.frameHashes.empty();
    std::ofstream hashOut;
    if (hashOnly) { hashOut.open(a.frameHashes); a.perUpdateOnly = true; }
    FILE* ffRaw = hashOnly ? nullptr : popen((a.ffmpeg + rawIn + "-c:v libx264 -preset fast -crf 11 -pix_fmt yuv420p \"" + perUpdate + "\"").c_str(), "w");
    if (!hashOnly && !ffRaw) throw std::runtime_error("cannot start ffmpeg");
    FILE* ffFinal = nullptr;
    const double elemsM = std::round(double(grid.cells()) / 1e6);
    const std::string label = !a.label.empty() ? a.label : "real time \xC2\xB7 " + std::to_string(int(elemsM)) + "M elements \xC2\xB7 one GPU";
    if (!a.perUpdateOnly) {
      // a small corner label, burnt in through an ASS subtitle
      const int fontSize = int(std::lround(24 * (H / 1080.0))), marginL = int(std::lround(32 * (W / 1920.0))), marginV = int(std::lround(26 * (H / 1080.0)));
      std::ofstream ass(a.out + ".ass");
      ass << "[Script Info]\nScriptType: v4.00+\nPlayResX: " << W << "\nPlayResY: " << H << "\n\n[V4+ Styles]\n"
          << "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
             "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
          << "Style: L,DejaVu Sans," << fontSize << ",&H28262624,&H28262624,&H50F4F4F2,&H00000000,0,0,0,0,100,100,0.4,0,1,1.2,0,1," << marginL << "," << marginL
          << "," << marginV << ",1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
          << "Dialogue: 0,0:00:00.00,9:59:59.00,L,,0,0,0,," << label << "\n";
      ass.close();
      ffFinal = popen((a.ffmpeg + rawIn + "-vf \"ass=" + a.out + ".ass\" -c:v libx264 -profile:v high -level:v 4.2 -preset slow -crf 18 -pix_fmt yuv420p -movflags +faststart \"" +
                       a.out + "\"").c_str(), "w");
      if (!ffFinal) throw std::runtime_error("cannot start ffmpeg");
    }
    struct Cap { FrameTiming tm; bool ctrl; double J, vol; bool haveStats; };
    std::vector<Cap> caps;
    const int stillFrames[8] = {215, 278, 408, 510, 578, 710, 830, a.frames - 1};
    const char* stillNames[8] = {"still_1_straight", "still_2_drag_p1", "still_3_drag_p3", "still_4_scurve", "still_5_drag_box", "still_6_parted", "still_7_orbit_a", "still_8_orbit_b"};
    const std::string dir = a.out.find('/') == std::string::npos ? "." : a.out.substr(0, a.out.rfind('/'));
    double tEnd = 0, tVid = 0, J = 0, vol = 0;
    bool haveStats = false;
    size_t written = 0;
    run([&](int f, const FrameState& st, const app::FootbridgePrimitives& built, const FrameTiming& tm) {
      std::vector<uint8_t> px = gpu.readTexture(target, W, H);
      if (f % 30 == 0 || f == a.frames - 1) { const topopt::Stats s = app::readStats(gpu, solver); J = s.J; vol = s.volFrac; haveStats = true; }
      // the load glyph, the spline with its handles and the cursor, composited on the CPU
      const app::LoadGlyph glyph = app::sampleDistributedLoad(st.points, cfg.loadGlyph);
      app::FootbridgeOverlay o;
      o.samples = built.samples; o.points = st.points; o.loadGlyph = &glyph;
      o.loadAlpha = f < 16 ? ease(f / 16.0) : 1.0;
      o.clearBox = st.clearBox;
      o.activeHandle = st.activeHandle; o.hoverHandle = st.hoverHandle; o.activeBox = st.activeBox; o.hoverBox = st.hoverBox;
      o.cursor = st.cursor; o.uiAlpha = st.uiAlpha; o.scale = H / 720.0;
      app::drawFootbridgeOverlay(px.data(), int(W), int(H), st.cam, o);
      if (hashOnly) { char hb[32]; std::snprintf(hb, sizeof hb, "%d %016llx\n", f, (unsigned long long)app::fnv1a(px.data(), px.size())); hashOut << hb; }
      else if (std::fwrite(px.data(), 1, px.size(), ffRaw) != px.size()) throw std::runtime_error("ffmpeg pipe closed");
      keepMin(f, tm);
      caps.push_back({tm, st.ctrlChanged, J, vol, haveStats});
      if (ffFinal) {  // hold the frame for its real duration
        tEnd += std::max(FRAME, best[size_t(f)].ms);
        while (tVid < tEnd) {
          if (std::fwrite(px.data(), 1, px.size(), ffFinal) != px.size()) throw std::runtime_error("ffmpeg pipe closed");
          tVid += FRAME; written++;
        }
      }
      if (a.stills) for (int k = 0; k < 8; k++) if (stillFrames[k] == f) app::writePng(dir + "/" + stillNames[k] + ".png", W, H, px.data());
      if (f % 100 == 0 || f == a.frames - 1)
        std::fprintf(stderr, "frame %4d/%d  total %.1f ms (controls %.2f, %u update(s) %.1f, render %.1f)  J %.3f  material %.1f%%\n", f, a.frames, tm.ms,
                     tm.ctrlMs, tm.k, tm.stepMs, tm.renderMs, J, 100 * vol);
    });
    if (ffRaw && pclose(ffRaw) != 0) throw std::runtime_error("ffmpeg (per-update stream) failed");
    if (ffFinal && pclose(ffFinal) != 0) throw std::runtime_error("ffmpeg (final video) failed");

    // per-frame record: the recording run's own timings, and the minima over all runs
    {
      std::ofstream js(a.out + ".json");
      js.precision(17);
      js << "{\"W\":" << W << ",\"H\":" << H << ",\"NX\":" << grid.nx << ",\"NY\":" << grid.ny << ",\"NZ\":" << grid.nz << ",\"FPS\":" << FPS << ",\"TOTAL_FRAMES\":" << a.frames
         << ",\"runs\":" << 1 + a.timingRuns << ",\"label\":\"" << label << "\",\"caps\":[";
      uint64_t updates = 0;
      for (size_t f = 0; f < caps.size(); f++) {
        const Cap& c = caps[f];
        const FrameTiming& b = best[f];
        updates += b.k;  // u: updates done after this frame; k of them in it, on grid 0 (full), 1 (coarse) or -1 (both)
        js << (f ? "," : "") << "{\"f\":" << f << ",\"u\":" << updates << ",\"k\":" << b.k << ",\"grid\":" << b.grid << ",\"ms\":" << c.tm.ms << ",\"ctrlMs\":" << c.tm.ctrlMs << ",\"stepMs\":" << c.tm.stepMs << ",\"renderMs\":"
           << c.tm.renderMs << ",\"ctrl\":" << (c.ctrl ? 1 : 0) << ",\"msMin\":" << b.ms << ",\"stepMsMin\":" << b.stepMs << ",\"renderMsMin\":" << b.renderMs << ",\"J\":";
        if (c.haveStats) js << c.J << ",\"vol\":" << c.vol; else js << "null,\"vol\":null";
        js << "}";
      }
      js << "]}\n";
    }
    auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.0 : v[v.size() / 2]; };
    std::vector<double> ms, stepMs, renMs, ctrlMs;
    double total = 0;
    uint64_t updates = 0, coarseUpdates = 0;
    int slow = 0;
    for (size_t f = 0; f < best.size(); f++) {
      ms.push_back(best[f].ms); stepMs.push_back(best[f].stepMs); renMs.push_back(best[f].renderMs);
      if (caps[f].ctrl) ctrlMs.push_back(best[f].ctrlMs);
      total += std::max(FRAME, best[f].ms);
      updates += best[f].k;
      if (best[f].grid == 1) coarseUpdates += best[f].k;
      if (best[f].ms > FRAME) slow++;
    }
    std::printf("%d frames, %d run(s): real-time duration %.2f s (%.1f frames/s, %d frames longer than 1/60 s); %llu updates (%.0f per second; %llu of them on the "
                "half-resolution grid); per-frame minimum GPU ms: median %.2f (updates %.2f, render %.2f, controls %.2f)\n",
                a.frames, 1 + a.timingRuns, total / 1000, a.frames / (total / 1000), slow, (unsigned long long)updates, updates / (total / 1000),
                (unsigned long long)coarseUpdates, med(ms), med(stepMs), med(renMs), med(ctrlMs));
    if (hashOnly) std::printf("wrote %s, %s.json\n", a.frameHashes.c_str(), a.out.c_str());
    else std::printf("wrote %s%s%s.perupdate.mkv, %s.json\n", a.perUpdateOnly ? "" : a.out.c_str(), a.perUpdateOnly ? "" : ", ", a.out.c_str(), a.out.c_str());
    gpu.waitIdle();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
