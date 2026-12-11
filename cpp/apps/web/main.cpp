// Web frontend: the interactive page, built from the same library with Emscripten (WebGPU through emdawnwebgpu).
// This file owns the device, the solver, the renderer and the frame scheduler; page.js owns the DOM (controls, status
// text, the load gizmo on a 2D overlay canvas) and calls the exported tp_* functions.
#include "common/scenes.h"
#include "topopt/topopt.h"

#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// event to the page: kind = "ready" | "message" | "error" | "gpuerror" | "lost"
EM_JS(void, tp_event, (const char* kind, const char* text), {
  if (Module.tpEvent) Module.tpEvent(UTF8ToString(kind), UTF8ToString(text));
});
// pixels of a frame for the 2D-canvas path (?readback=1)
EM_JS(void, tp_present_pixels, (const uint8_t* px, int w, int h), {
  if (Module.tpPixels) Module.tpPixels(HEAPU8.subarray(px, px + w * h * 4), w, h);
});

namespace {

struct TsRead { wgpu::Buffer buf; std::shared_ptr<int> state = std::make_shared<int>(0); uint32_t k = 0; int grid = 0; };  // 0 free, 1 mapping, 2 mapped

struct WebApp {
  wgpu::Instance instance;
  wgpu::Adapter adapter;
  wgpu::Device device;
  wgpu::Surface surface;
  wgpu::TextureFormat format = wgpu::TextureFormat::BGRA8Unorm;
  bool timestamps = false, readback = false, classic = false, failed = false;
  topopt::Grid grid;
  std::unique_ptr<topopt::Solver> solver;
  std::unique_ptr<topopt::Renderer> renderer;
  uint32_t W = 0, H = 0;
  const app::Scene* scene = nullptr;
  topopt::Camera cam;
  topopt::Load load;
  bool pendingLoad = false, needVolume = true, viewDirty = true, running = true, busy = true, announced = false;
  // footbridge scene: its own solver (f32 work vectors), control points and clearance box edited by the page
  bool solverIsFB = false, pendingFB = false, fbHighlight = false;
  std::optional<app::FootbridgeState> fb;
  // scheduler: updates per frame from the GPU time of the previous frames (see page notes in 3d.html)
  double manualK = -1, targetMs = 14, budget = 14, maxpix = 1.0e6, kf = 1, acc = 0, cEst = -1, rEst = -1;
  // the cost of an update on the full grid [0] and on the coarse grid [1] (the opening, after a move of the controls)
  double cGrid[2] = {-1, -1};
  bool coarseNow = false;
  int inflight = 0;
  uint64_t updates = 0, updCount = 0, frames = 0, rafCount = 0, encoded = 0;
  double fpsT0 = 0, fps = 0, updRate = 0, rafRate = 60, startT = 0, readyT = 0;
  wgpu::QuerySet qs;
  wgpu::Buffer qResolve;
  std::vector<TsRead> tsPool;
  // readback path
  wgpu::Buffer rb;
  std::shared_ptr<int> rbState = std::make_shared<int>(0);
  std::shared_ptr<int> alive = std::make_shared<int>(1);
};
WebApp* A = nullptr;

void fail(const std::string& text) {
  if (A) { A->failed = true; A->busy = true; }
  tp_event("error", text.c_str());
}
std::string str(wgpu::StringView s) { return s.data ? std::string(s.data, s.length == WGPU_STRLEN ? std::strlen(s.data) : s.length) : std::string(); }

void createRenderer() {
  topopt::RendererOptions ro;
  ro.width = A->W; ro.height = A->H;
  ro.look = A->classic ? topopt::RendererOptions::Look::Classic : topopt::RendererOptions::Look::Studio;
  A->renderer = std::make_unique<topopt::Renderer>(A->device, A->grid, A->solver->phi(), ro);
  A->needVolume = true; A->viewDirty = true;
  if (A->readback) {
    wgpu::BufferDescriptor bd;
    bd.size = uint64_t(A->W) * A->H * 4;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    A->rb = A->device.CreateBuffer(&bd);
    A->rbState = std::make_shared<int>(0);
  } else {
    wgpu::SurfaceConfiguration cfg;
    cfg.device = A->device;
    cfg.format = A->format;
    cfg.width = A->W; cfg.height = A->H;
    cfg.alphaMode = wgpu::CompositeAlphaMode::Opaque;
    A->surface.Configure(&cfg);
  }
}

void onDevice() {
  WebApp& a = *A;
  a.timestamps = a.device.HasFeature(wgpu::FeatureName::TimestampQuery);
  if (a.timestamps) {
    wgpu::QuerySetDescriptor qd;
    // two query pairs: emdawnwebgpu passes an unset begin/end index on as 4294967295, which the browser rejects,
    // so the pass at the start of the frame and the one at its end each write both of theirs
    qd.type = wgpu::QueryType::Timestamp; qd.count = 4;
    a.qs = a.device.CreateQuerySet(&qd);
    wgpu::BufferDescriptor bd;
    bd.size = 32; bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
    a.qResolve = a.device.CreateBuffer(&bd);
    for (int i = 0; i < 4; i++) {
      TsRead t;
      wgpu::BufferDescriptor rd;
      rd.size = 32; rd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
      t.buf = a.device.CreateBuffer(&rd);
      a.tsPool.push_back(std::move(t));
    }
  }
  if (!a.readback) {
    wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvas;
    canvas.selector = "#gpu";
    wgpu::SurfaceDescriptor sd;
    sd.nextInChain = &canvas;
    a.surface = a.instance.CreateSurface(&sd);
    wgpu::SurfaceCapabilities caps;
    a.surface.GetCapabilities(a.adapter, &caps);
    a.format = caps.formatCount ? caps.formats[0] : wgpu::TextureFormat::BGRA8Unorm;
  }
  char m[128];
  std::snprintf(m, sizeof m, "Allocating the %u\xC3\x97%u\xC3\x97%u grid\xE2\x80\xA6", a.grid.nx, a.grid.ny, a.grid.nz);
  tp_event("message", m);
  try {
    a.solver = std::make_unique<topopt::Solver>(a.device, a.grid, app::solverParams(*a.scene));
    a.solverIsFB = a.scene->footbridge;
    tp_event("device", "");
  } catch (const std::exception& e) {
    fail(std::string("Error: ") + e.what());
  }
}

void startScene(const app::Scene* sc) {
  WebApp& a = *A;
  a.busy = true; a.announced = false;
  a.scene = sc;
  tp_event("message", "Setting up the scene\xE2\x80\xA6");
  try {
    if (sc->footbridge != a.solverIsFB) {  // the footbridge and the other scenes need different solvers
      a.renderer.reset();
      a.solver.reset();
      a.solver = std::make_unique<topopt::Solver>(a.device, a.grid, app::solverParams(*sc));
      a.solverIsFB = sc->footbridge;
      if (a.W) createRenderer();
    }
    a.solver->setParams(app::solverParams(*sc, a.solver->params()));
    a.solver->setScene(sc->supports);
    a.pendingLoad = false; a.pendingFB = false; a.fbHighlight = false;
    if (sc->footbridge) {
      a.fb.emplace();
      a.fb->cfg = app::defaultFootbridgeConfig(a.grid.lx(), a.grid.lz());
      a.fb->rebuild(a.grid.ny);
      a.solver->setPrimitives(a.fb->prims, {.ribbonLoad = true, .totalF = a.fb->cfg.totalF});
    } else {
      a.fb.reset();
      a.solver->clearRegions();
      a.load = sc->load;
      a.solver->setLoad(a.load);
    }
    a.solver->init();
    a.cam = sc->cam;
    a.updates = 0; a.encoded = 0; a.acc = 0; a.startT = emscripten_get_now();
    a.needVolume = true; a.viewDirty = true;
  } catch (const std::exception& e) {
    fail(std::string("Error: ") + e.what());
  }
}

// ms: GPU time of a frame that ran k updates and rendered
// updates per frame for the grid that runs now, from what an update on it cost in earlier frames (the two grids
// differ by a factor of about six; while one of them has not been measured, the other one's cost stands in)
void chooseK() {
  WebApp& a = *A;
  if (a.manualK > 0) return;
  double c = a.cGrid[a.coarseNow ? 1 : 0];
  if (c < 0) { const double o = a.cGrid[a.coarseNow ? 0 : 1]; if (o > 0) c = a.coarseNow ? o / 6 : o * 6; }
  if (c < 0) return;
  a.cEst = c;
  a.kf = std::min(16.0, std::max(1.0, (a.budget - (a.rEst < 0 ? 1 : a.rEst)) / c));
}
void adaptUpdates(double ms, uint32_t k, int grid) {
  WebApp& a = *A;
  if (!(ms > 0) || ms > 500) return;
  if (k == 0) { a.rEst = a.rEst < 0 ? ms : 0.9 * a.rEst + 0.1 * ms; return; }
  if (grid < 0) return;  // a frame in which the grid changed
  const double c = std::max(0.1, (ms - (a.rEst < 0 ? 1 : a.rEst)) / k);
  double& e = a.cGrid[grid];
  e = e < 0 ? c : 0.8 * e + 0.2 * c;
  chooseK();
}

void frame(double now) {
  WebApp& a = *A;
  a.rafCount++;
  if (a.failed || !a.solver) return;
  a.instance.ProcessEvents();
  a.solver->update();
  for (TsRead& t : a.tsPool) {
    if (*t.state != 2) continue;
    const int64_t* p = static_cast<const int64_t*>(t.buf.GetConstMappedRange(0, 32));
    const double ms = p ? double(p[3] - p[0]) / 1e6 : 0;
    t.buf.Unmap();
    *t.state = 0;
    adaptUpdates(ms, t.k, t.grid);
  }
  if (a.busy && a.solver->ready() && a.renderer) {  // scene set up: the first update runs with the next frame
    a.busy = false;
    // the frame-rate window starts with the scene: the frames before it (set-up, the first use of the pipelines) say
    // nothing about what the budget should be
    a.frames = 0; a.updCount = 0; a.rafCount = 0; a.fpsT0 = now; a.readyT = now;
    if (!a.announced) { a.announced = true; tp_event("ready", a.scene->key.c_str()); }
    return;
  }
  if (a.busy || !a.renderer || a.inflight >= 2) return;
  if (a.pendingLoad) {
    a.solver->setLoad(a.load);
    a.pendingLoad = false; a.viewDirty = true; a.needVolume = true;
  }
  const bool hasPendingFB = a.fb && a.pendingFB;
  if (!a.running && !a.viewDirty && !hasPendingFB) return;
  uint32_t kUsed = 0;
  if (a.solver->onCoarseGrid() != a.coarseNow) { a.coarseNow = !a.coarseNow; a.acc = 0; chooseK(); }
  if (a.running) { a.acc += a.kf; kUsed = uint32_t(std::floor(a.acc)); a.acc -= kUsed; }
  wgpu::CommandEncoder enc = a.device.CreateCommandEncoder();
  TsRead* ts = nullptr;
  if (a.running && a.timestamps) for (TsRead& t : a.tsPool) if (*t.state == 0) { ts = &t; break; }
  if (ts) {
    wgpu::PassTimestampWrites tw;
    tw.querySet = a.qs; tw.beginningOfPassWriteIndex = 0; tw.endOfPassWriteIndex = 1;
    wgpu::ComputePassDescriptor d;
    d.timestampWrites = &tw;
    enc.BeginComputePass(&d).End();
  }
  if (hasPendingFB) {  // moved handles: new regions and load map, in this frame's encoder
    a.fb->rebuild(a.grid.ny);
    a.solver->setPrimitives(a.fb->prims, {.ribbonLoad = true, .totalF = a.fb->cfg.totalF});
    a.solver->encodeControls(enc);
    a.pendingFB = false; a.viewDirty = true; a.needVolume = true;
  }
  // (a frame's updates end where the grid changes: the next frame's count is the other grid's)
  int frameGrid = a.coarseNow ? 1 : 0;
  for (uint32_t k = 0; k < kUsed; k++) {
    a.solver->encodeStep(enc);
    if (a.solver->onCoarseGrid() != a.coarseNow) { frameGrid = k == 0 ? (a.coarseNow ? 0 : 1) : -1; kUsed = k + 1; break; }
  }
  a.encoded += kUsed;
  a.solver->encodeShow(enc);
  a.renderer->setView(a.cam, a.load, a.scene->supports, a.fb ? a.fb->viewExtras(a.fbHighlight) : topopt::ViewExtras{});
  // the volume (display bytes, gradient, bricks, pyramid) is rebuilt only when phi changed; camera-only frames just march
  const bool volume = kUsed > 0 || a.needVolume;
  bool copied = false;
  if (a.readback) {
    a.renderer->encode(enc, volume);
    if (*a.rbState == 0) { enc.CopyBufferToBuffer(a.renderer->output(), 0, a.rb, 0, uint64_t(a.W) * a.H * 4); copied = true; }
  } else {
    wgpu::SurfaceTexture st;
    a.surface.GetCurrentTexture(&st);
    if (!st.texture) return;
    a.renderer->encodeTo(enc, st.texture.CreateView(), a.format, volume);
  }
  a.needVolume = false; a.viewDirty = false;
  if (ts) {
    wgpu::PassTimestampWrites tw;
    tw.querySet = a.qs; tw.beginningOfPassWriteIndex = 2; tw.endOfPassWriteIndex = 3;
    wgpu::ComputePassDescriptor d;
    d.timestampWrites = &tw;
    enc.BeginComputePass(&d).End();
    enc.ResolveQuerySet(a.qs, 0, 4, a.qResolve, 0);
    enc.CopyBufferToBuffer(a.qResolve, 0, ts->buf, 0, 32);
  }
  const double tSubmit = emscripten_get_now();
  wgpu::CommandBuffer cb = enc.Finish();
  a.device.GetQueue().Submit(1, &cb);
  if (copied) {  // the frame goes to the 2D canvas as soon as it is mapped
    *a.rbState = 1;
    std::shared_ptr<int> st = a.rbState;
    const wgpu::Buffer rb = a.rb;
    const uint32_t w = a.W, h = a.H;
    rb.MapAsync(wgpu::MapMode::Read, 0, uint64_t(w) * h * 4, wgpu::CallbackMode::AllowSpontaneous, [st, rb, w, h](wgpu::MapAsyncStatus s, wgpu::StringView) {
      if (s == wgpu::MapAsyncStatus::Success) {
        const uint8_t* p = static_cast<const uint8_t*>(rb.GetConstMappedRange(0, uint64_t(w) * h * 4));
        if (p) tp_present_pixels(p, int(w), int(h));
        rb.Unmap();
      }
      *st = 0;
    });
  }
  a.inflight++;
  const bool wallTime = !a.timestamps && a.running;
  a.device.GetQueue().OnSubmittedWorkDone(wgpu::CallbackMode::AllowSpontaneous, [kUsed, tSubmit, wallTime, frameGrid](wgpu::QueueWorkDoneStatus, wgpu::StringView) {
    if (!A) return;
    A->inflight--;
    A->frames++; A->updates += kUsed; A->updCount += kUsed;
    if (wallTime) adaptUpdates(emscripten_get_now() - tSubmit, kUsed, frameGrid);
  });
  if (ts) {
    ts->k = kUsed; ts->grid = frameGrid;
    *ts->state = 1;
    std::shared_ptr<int> st = ts->state;
    ts->buf.MapAsync(wgpu::MapMode::Read, 0, 32, wgpu::CallbackMode::AllowSpontaneous,
                     [st](wgpu::MapAsyncStatus s, wgpu::StringView) { *st = s == wgpu::MapAsyncStatus::Success ? 2 : 0; });
  }
  if (now - a.fpsT0 > 500) {
    const double dt = now - a.fpsT0;
    a.fps = a.frames * 1000 / dt; a.updRate = a.updCount * 1000 / dt; a.rafRate = a.rafCount * 1000 / dt;
    if (a.running && !a.busy && a.manualK <= 0) {  // the budget shrinks when frames get dropped and grows back otherwise
      if (a.fps < 0.92 * a.rafRate) { if (now - a.readyT > 1500) a.budget = std::max(std::min(6.0, a.targetMs), a.budget * 0.9); }
      else if (a.fps > 0.97 * a.rafRate) a.budget = std::min(a.targetMs, a.budget + 0.25);
    }
    a.frames = 0; a.updCount = 0; a.rafCount = 0; a.fpsT0 = now;
  }
}

}  // namespace

extern "C" {

// ny: grid 2ny x ny x ny. readback: draw through a 2D canvas (headless browsers without a GPU swap chain).
// solver options of the page (?sparse=, ?coarse=, ?move=, ?gate=); call before tp_init. A negative count or a
// gateEnergy <= 0 leaves the demos' default.
EMSCRIPTEN_KEEPALIVE void tp_set_options(int sparse, int coarseStart, double gateEnergy, int coarseOnMove) {
  app::demoOptions().sparse = sparse != 0;
  if (coarseStart >= 0) { app::demoOptions().coarseStart = coarseStart; app::demoOptions().coarseStart2 = std::min(app::demoOptions().coarseStart2, coarseStart); }
  if (coarseOnMove >= 0) app::demoOptions().coarseOnMove = coarseOnMove;
  if (gateEnergy > 0) app::demoOptions().gateEnergy = gateEnergy;
}
// ?adapt=T: the tolerance of the adaptive end of the coarse phases (0: they last ?coarse= / ?move= updates)
EMSCRIPTEN_KEEPALIVE void tp_set_adapt(double tol) { app::demoOptions().coarseAdaptTol = tol; }
// ?coarseview=blocks (0): the coarse grid's design is shown as blocks of 2x2x2 cells instead of interpolated (1, the default)
EMSCRIPTEN_KEEPALIVE void tp_set_coarse_view(int linear) { app::demoOptions().coarseShowLinear = linear != 0; }
EMSCRIPTEN_KEEPALIVE void tp_init(int ny, int sceneIndex, int readback, int classic, double budget, double maxpix, double manualK) {
  A = new WebApp;
  A->grid = {uint32_t(2 * ny), uint32_t(ny), uint32_t(ny)};
  A->scene = &app::scenes()[size_t(std::clamp(sceneIndex, 0, int(app::scenes().size()) - 1))];
  A->readback = readback != 0; A->classic = classic != 0;
  A->targetMs = A->budget = budget; A->maxpix = maxpix; A->manualK = manualK;
  if (manualK > 0) A->kf = manualK;
  A->cam = A->scene->cam;
  A->instance = wgpu::CreateInstance(nullptr);
  wgpu::RequestAdapterOptions ao;
  ao.powerPreference = wgpu::PowerPreference::HighPerformance;
  A->instance.RequestAdapter(&ao, wgpu::CallbackMode::AllowSpontaneous, [](wgpu::RequestAdapterStatus s, wgpu::Adapter adapter, wgpu::StringView) {
    if (s != wgpu::RequestAdapterStatus::Success || !adapter) return fail("No WebGPU adapter available.");
    A->adapter = adapter;
    static std::vector<wgpu::FeatureName> features;
    features.clear();
    for (wgpu::FeatureName f : {wgpu::FeatureName::Float32Filterable, wgpu::FeatureName::TimestampQuery})
      if (adapter.HasFeature(f)) features.push_back(f);
    wgpu::Limits adapterLimits;
    adapter.GetLimits(&adapterLimits);
    wgpu::Limits limits;  // the large storage limits the 3D grids need
    limits.maxStorageBufferBindingSize = adapterLimits.maxStorageBufferBindingSize;
    limits.maxBufferSize = adapterLimits.maxBufferSize;
    wgpu::DeviceDescriptor dd;
    dd.requiredFeatureCount = features.size();
    dd.requiredFeatures = features.data();
    dd.requiredLimits = &limits;
    dd.SetUncapturedErrorCallback([](const wgpu::Device&, wgpu::ErrorType, wgpu::StringView message) { tp_event("gpuerror", str(message).c_str()); });
    dd.SetDeviceLostCallback(wgpu::CallbackMode::AllowSpontaneous, [](const wgpu::Device&, wgpu::DeviceLostReason reason, wgpu::StringView message) {
      if (reason != wgpu::DeviceLostReason::Destroyed) tp_event("lost", str(message).c_str());
    });
    adapter.RequestDevice(&dd, wgpu::CallbackMode::AllowSpontaneous, [](wgpu::RequestDeviceStatus s2, wgpu::Device device, wgpu::StringView m) {
      if (s2 != wgpu::RequestDeviceStatus::Success || !device) return fail("No WebGPU device: " + str(m));
      A->device = device;
      onDevice();
    });
  });
}

EMSCRIPTEN_KEEPALIVE void tp_start_scene(int index) {
  if (A && A->solver && !A->failed) startScene(&app::scenes()[size_t(std::clamp(index, 0, int(app::scenes().size()) - 1))]);
}
// internal image size (the page caps it at ~1 megapixel and scales the canvas with CSS)
EMSCRIPTEN_KEEPALIVE void tp_resize(int w, int h) {
  if (!A || !A->solver || A->failed) return;
  if (A->renderer && A->W == uint32_t(w) && A->H == uint32_t(h)) return;
  A->W = uint32_t(w); A->H = uint32_t(h);
  try { createRenderer(); } catch (const std::exception& e) { fail(std::string("Error: ") + e.what()); }
}
EMSCRIPTEN_KEEPALIVE void tp_set_camera(double az, double el, double dist, double fov, int hasTarget, double tx, double ty, double tz) {
  if (!A) return;
  A->cam.az = az; A->cam.el = el; A->cam.dist = dist; A->cam.fov = fov; A->viewDirty = true;
  if (hasTarget) A->cam.target = std::array<double, 3>{tx, ty, tz}; else A->cam.target.reset();
}
// footbridge: move control point i / the clearance box (the page clamps them); highlight the box while it is
// hovered or dragged. The new regions go to the solver with the next frame.
EMSCRIPTEN_KEEPALIVE void tp_fb_set_point(int i, double x, double y, double z) {
  if (!A || !A->fb || i < 0 || size_t(i) >= A->fb->cfg.points.size()) return;
  A->fb->cfg.points[size_t(i)] = {x, y, z};
  A->fb->rebuild(A->grid.ny);
  A->pendingFB = true; A->viewDirty = true;
}
EMSCRIPTEN_KEEPALIVE void tp_fb_set_box(double cx, double cy, double cz) {
  if (!A || !A->fb) return;
  A->fb->cfg.clearBox.cx = cx; A->fb->cfg.clearBox.cy = cy; A->fb->cfg.clearBox.cz = cz;
  A->pendingFB = true; A->viewDirty = true;
}
EMSCRIPTEN_KEEPALIVE void tp_fb_highlight(int on) {
  if (!A || A->fbHighlight == (on != 0)) return;
  A->fbHighlight = on != 0; A->viewDirty = true;
}
// footbridge state for the page's overlay: {points, samples, clearBox, loadGlyph: {arrowLen, arrows: [{tip, tail, alpha}]}}
EMSCRIPTEN_KEEPALIVE const char* tp_fb_json() {
  static std::string s;
  s.clear();
  if (!A || !A->fb) return (s = "null").c_str();
  char b[256];
  auto v3 = [&](const app::Vec3& p) { std::snprintf(b, sizeof b, "[%.17g,%.17g,%.17g]", p[0], p[1], p[2]); return std::string(b); };
  auto list = [&](const std::vector<app::Vec3>& ps) { std::string o = "["; for (size_t i = 0; i < ps.size(); i++) o += (i ? "," : "") + v3(ps[i]); return o + "]"; };
  const app::FootbridgeState& f = *A->fb;
  const app::ClearBox& c = f.cfg.clearBox;
  s = "{\"points\":" + list(f.cfg.points) + ",\"samples\":" + list(f.samples);
  std::snprintf(b, sizeof b, ",\"clearBox\":{\"enabled\":%s,\"cx\":%.17g,\"cy\":%.17g,\"cz\":%.17g,\"sx\":%.17g,\"sy\":%.17g,\"sz\":%.17g}", c.enabled ? "true" : "false",
                c.cx, c.cy, c.cz, c.sx, c.sy, c.sz);
  s += b;
  std::snprintf(b, sizeof b, ",\"loadGlyph\":{\"arrowLen\":%.17g,\"arrows\":[", f.glyph.arrowLen);
  s += b;
  for (size_t i = 0; i < f.glyph.arrows.size(); i++) {
    char al[64];
    std::snprintf(al, sizeof al, ",\"alpha\":%.17g}", f.glyph.arrows[i].alpha);
    s += std::string(i ? "," : "") + "{\"tip\":" + v3(f.glyph.arrows[i].tip) + ",\"tail\":" + v3(f.glyph.arrows[i].tail) + al;
  }
  return (s += "]}}").c_str();
}
EMSCRIPTEN_KEEPALIVE void tp_set_load(double cx, double cy, double cz) {
  if (!A) return;
  A->load.cx = cx; A->load.cy = cy; A->load.cz = cz; A->pendingLoad = true; A->viewDirty = true;
}
EMSCRIPTEN_KEEPALIVE void tp_set_running(int running) { if (A) A->running = running != 0; }
// asks for fresh statistics (objective, material fraction); they show up in tp_status a little later
EMSCRIPTEN_KEEPALIVE void tp_request_stats() { if (A && A->solver && !A->busy && !A->failed) A->solver->requestStats(); }
EMSCRIPTEN_KEEPALIVE void tp_frame(double now) {
  if (!A) return;
  try { frame(now); } catch (const std::exception& e) { fail(std::string("Error: ") + e.what()); }
}
// scenes for the page's controls: [{key, name, footbridge, load: {cx, cy, cz, w, wz, F}, cam: {az, el, dist, fov, target}}]
EMSCRIPTEN_KEEPALIVE const char* tp_scenes_json() {
  static std::string s;
  s = "[";
  for (const app::Scene& sc : app::scenes()) {
    char b[768], tgt[128] = "null";
    if (sc.cam.target) std::snprintf(tgt, sizeof tgt, "[%.17g,%.17g,%.17g]", (*sc.cam.target)[0], (*sc.cam.target)[1], (*sc.cam.target)[2]);
    std::snprintf(b, sizeof b,
                  "%s{\"key\":\"%s\",\"name\":\"%s\",\"footbridge\":%s,\"load\":{\"cx\":%.17g,\"cy\":%.17g,\"cz\":%.17g,\"w\":%.17g,\"wz\":%.17g,\"F\":%.17g},"
                  "\"cam\":{\"az\":%.17g,\"el\":%.17g,\"dist\":%.17g,\"fov\":%.17g,\"target\":%s}}",
                  s.size() > 1 ? "," : "", sc.key.c_str(), sc.name.c_str(), sc.footbridge ? "true" : "false", sc.load.cx, sc.load.cy, sc.load.cz, sc.load.w, sc.load.wz,
                  sc.load.F, sc.cam.az, sc.cam.el, sc.cam.dist, sc.cam.fov, tgt);
    s += b;
  }
  return (s += "]").c_str();
}
// out[0..16]: fps, updates/s, rAF rate, budget, kf, cEst, rEst, updates (completed), J, volFrac, stats serial, busy, updates (encoded), loadPad, C, residual,
// coarse (1 while the half-resolution grid runs: the opening, or after a move of the controls)
EMSCRIPTEN_KEEPALIVE void tp_status(double* out) {
  if (!A || !A->solver) { for (int i = 0; i < 17; i++) out[i] = 0; return; }
  if (!A->busy && !A->failed) A->solver->update();  // statistics also arrive while no frames run (paused page)
  const topopt::Stats& st = A->solver->stats();
  const double v[16] = {A->fps, A->updRate, A->rafRate, A->budget, A->kf, A->cEst, A->rEst, double(A->updates), st.J, st.volFrac,
                        double(A->solver->statsSerial()), A->busy ? 1.0 : 0.0, double(A->encoded), double(A->solver->params().loadPad), st.C, st.res};
  for (int i = 0; i < 16; i++) out[i] = v[i];
  out[16] = A->solver->onCoarseGrid() ? 1.0 : 0.0;
}

}  // extern "C"

int main() { return 0; }
