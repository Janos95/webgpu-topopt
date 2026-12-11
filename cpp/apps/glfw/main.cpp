// Windowed frontend (GLFW): the same interactive demo as the web page, natively.
//   drag: orbit   wheel: zoom   gizmo at the load: drag an axis arrow or the center handle to move the load
//   1 2 3 4: scene (4: footbridge, with spline and clearance-box handles)   G: next grid size   Space: pause   R: restart   L: studio / classic look   Esc: quit
//
//   topopt_window [--scene base|corners|deck|footbridge] [--n N] [--size WxH] [--fullscreen] [--k K] [--budget MS] [--maxpix P]
//                 [--report SECONDS]     run for SECONDS after the solver is ready, print the frame pacing, exit
//                 [--selftest]           scripted drags (load gizmo; on the footbridge a control point and the clearance
//                                        box) through the handlers that the mouse callbacks call, then exit 0 / 1
//                 [--platform x11|wayland]   window system (default: GLFW's choice)
//                 [--present fifo|mailbox|immediate]   fifo (default) waits for the display's refresh
//                 [--sparse 0|1] [--coarse-start N]    sparse updates (default 1); the first N updates at half the resolution (default 200)
//                 [--coarse-move N]      N updates at half the resolution after a move of the controls (default 100)
//                 [--gate G]             relative energy error of the state below which the design moves (default 1e-2)
//
// Every frame shows the optimizer's current iterate. Updates per frame follow the page's scheduler: at least one, more
// only while the frame's GPU time (timestamp queries) stays within the budget.
#include "common/native.h"
#include "common/scenes.h"
#include "topopt/topopt.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// GLFW's native access, declared here so that the X11 / Win32 headers are not needed
extern "C" {
#if defined(_WIN32)
void* glfwGetWin32Window(GLFWwindow* window);
#else
// (weak: a GLFW built for only one of the two window systems lacks the other pair)
void* glfwGetX11Display(void) __attribute__((weak));
unsigned long glfwGetX11Window(GLFWwindow* window) __attribute__((weak));
void* glfwGetWaylandDisplay(void) __attribute__((weak));
void* glfwGetWaylandWindow(GLFWwindow* window) __attribute__((weak));
#endif
}

namespace {

using V3 = std::array<double, 3>;
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 mul(const V3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
V3 nrm(const V3& a) { return mul(a, 1 / std::sqrt(dot(a, a))); }

struct Args {
  std::string scene = "base", platform, present = "fifo";
  uint32_t n = 128, width = 1280, height = 720;
  bool fullscreen = false;
  double k = -1, budget = 14, maxpix = 1.0e6, report = 0;
  bool selftest = false;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); std::exit(2); } return argv[++i]; };
    if (k == "--scene") a.scene = next();
    else if (k == "--n") a.n = uint32_t(std::atoi(next()));
    else if (k == "--size") std::sscanf(next(), "%ux%u", &a.width, &a.height);
    else if (k == "--fullscreen") a.fullscreen = true;
    else if (k == "--k") a.k = std::atof(next());
    else if (k == "--budget") a.budget = std::atof(next());
    else if (k == "--maxpix") a.maxpix = std::atof(next());
    else if (k == "--report") a.report = std::atof(next());
    else if (k == "--sparse") app::demoOptions().sparse = std::atoi(next()) != 0;
    else if (k == "--coarse-start") { app::demoOptions().coarseStart = std::atoi(next()); app::demoOptions().coarseStart2 = std::min(app::demoOptions().coarseStart2, app::demoOptions().coarseStart); }
    else if (k == "--coarse-move") app::demoOptions().coarseOnMove = std::atoi(next());
    else if (k == "--gate") { const double gate = std::atof(next()); if (gate > 0) app::demoOptions().gateEnergy = gate; }
    else if (k == "--selftest") a.selftest = true;
    else if (k == "--platform") a.platform = next();
    else if (k == "--present") a.present = next();
    else { std::fprintf(stderr, "usage: topopt_window [--scene base|corners|deck|footbridge] [--n N] [--size WxH] [--fullscreen] [--k K] [--budget MS] [--maxpix P] [--report SECONDS] [--selftest] [--platform x11|wayland] [--present fifo|mailbox|immediate]\n"); std::exit(2); }
  }
  return a;
}

wgpu::Surface createSurface(const wgpu::Instance& instance, GLFWwindow* window) {
  wgpu::SurfaceDescriptor sd;
#if defined(_WIN32)
  wgpu::SurfaceSourceWindowsHWND src;
  src.hwnd = glfwGetWin32Window(window);
  src.hinstance = nullptr;
  sd.nextInChain = &src;
  return instance.CreateSurface(&sd);
#else
  if (glfwGetPlatform() == GLFW_PLATFORM_WAYLAND && glfwGetWaylandDisplay && glfwGetWaylandWindow) {
    wgpu::SurfaceSourceWaylandSurface src;
    src.display = glfwGetWaylandDisplay();
    src.surface = glfwGetWaylandWindow(window);
    sd.nextInChain = &src;
    return instance.CreateSurface(&sd);
  }
  if (!glfwGetX11Display || !glfwGetX11Window) return nullptr;
  wgpu::SurfaceSourceXlibWindow src;
  src.display = glfwGetX11Display();
  src.window = glfwGetX11Window(window);
  sd.nextInChain = &src;
  return instance.CreateSurface(&sd);
#endif
}

// ---------------------------------------------------------------- 2D pieces drawn by the app itself
// upscale: the renderer's image (at most ~1 megapixel) stretched over the window with linear filtering
const char* kUpscaleWGSL = R"(
@group(0) @binding(0) var S: texture_2d<f32>;
@group(0) @binding(1) var SM: sampler;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return VO(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}
@fragment fn fs(v: VO) -> @location(0) vec4f { return vec4f(textureSampleLevel(S, SM, v.uv, 0.0).rgb, 1.0); }
)";
// overlay: colored triangles in window pixels (the load gizmo)
const char* kOverlayWGSL = R"(
struct U { size: vec2f, pad: vec2f };
@group(0) @binding(0) var<uniform> P: U;
struct VO { @builtin(position) pos: vec4f, @location(0) color: vec4f };
@vertex fn vs(@location(0) p: vec2f, @location(1) c: vec4f) -> VO {
  return VO(vec4f(p.x / P.size.x * 2.0 - 1.0, 1.0 - p.y / P.size.y * 2.0, 0.0, 1.0), c);
}
@fragment fn fs(v: VO) -> @location(0) vec4f { return v.color; }
)";

struct Color { float r, g, b, a; };
struct OverlayVertex { float x, y; Color c; };
struct Shapes {
  std::vector<OverlayVertex> v;
  void tri(double ax, double ay, double bx, double by, double cx, double cy, Color c) {
    v.push_back({float(ax), float(ay), c}); v.push_back({float(bx), float(by), c}); v.push_back({float(cx), float(cy), c});
  }
  void line(double ax, double ay, double bx, double by, double w, Color c) {  // with round caps
    const double dx = bx - ax, dy = by - ay, l = std::max(1e-6, std::hypot(dx, dy)), nx = -dy / l * w / 2, ny = dx / l * w / 2;
    tri(ax + nx, ay + ny, bx + nx, by + ny, bx - nx, by - ny, c);
    tri(ax + nx, ay + ny, bx - nx, by - ny, ax - nx, ay - ny, c);
    disc(ax, ay, w / 2, c); disc(bx, by, w / 2, c);
  }
  void disc(double x, double y, double r, Color c) {
    const int n = 28;
    for (int i = 0; i < n; i++) {
      const double a0 = 6.283185307179586 * i / n, a1 = 6.283185307179586 * (i + 1) / n;
      tri(x, y, x + r * std::cos(a0), y + r * std::sin(a0), x + r * std::cos(a1), y + r * std::sin(a1), c);
    }
  }
};

struct App {
  Args args;
  GLFWwindow* window = nullptr;
  app::Gpu gpu;
  wgpu::Surface surface;
  wgpu::TextureFormat format = wgpu::TextureFormat::BGRA8Unorm;
  uint32_t fbW = 0, fbH = 0;  // framebuffer (surface) size
  uint32_t rW = 0, rH = 0;    // renderer size (capped at maxpix)

  const app::Scene* scene = nullptr;
  uint32_t n = 128;
  topopt::Grid grid;
  std::unique_ptr<topopt::Solver> solver;
  std::unique_ptr<topopt::Renderer> renderer;
  wgpu::Texture image;
  wgpu::TextureView imageView;
  wgpu::RenderPipeline upscale, overlay;
  wgpu::BindGroup upscaleBG, overlayBG;
  wgpu::Sampler linear;
  wgpu::Buffer overlayU, overlayVB;
  uint64_t overlayCap = 0;
  bool classic = false;

  topopt::Camera cam;
  topopt::Load load;
  bool pendingLoad = false, needVolume = true, running = true;
  int surfaceFailures = 0;

  // scheduler (as the web page)
  double budget = 14, kf = 1, acc = 0, cEst = -1, rEst = -1, refresh = 60;
  uint64_t updates = 0, updCount = 0, frames = 0;
  double fpsT0 = 0, fps = 0, updRate = 0;
  // GPU time of frames
  wgpu::QuerySet qs;
  wgpu::Buffer qResolve;
  struct TsRead { wgpu::Buffer buf; std::shared_ptr<int> state = std::make_shared<int>(0); uint32_t k = 0; };  // state 0 free, 1 mapping, 2 mapped
  std::vector<TsRead> tsPool;
  // pacing report
  double readyAt = -1, lastFrameT = -1;
  std::vector<double> frameMs, gpuMs;
  uint64_t reportUpdates0 = 0;

  // interaction
  // kind 0 none, 1 orbit, 2 axis, 3 free, 4 footbridge control point `index`, 5 clearance box
  struct Drag { int kind = 0; V3 p0{}; double m0x = 0, m0y = 0, vx = 0, vy = 0; V3 d{}; double lastX = 0, lastY = 0; int index = -1; } drag;
  int hover = -1;  // -1 none, 0..2 axis, 3 center; footbridge: 10 + control point index, 100 = clearance box
  // footbridge scene: its own solver (f32 work vectors), spline control points and the clearance box
  bool solverIsFB = false, pendingFB = false;
  std::optional<app::FootbridgeState> fb;
  // --selftest: a cursor position that replaces the real one, and what the test remembers
  std::optional<std::array<double, 2>> fakeCursor;
  int stFrame = -1;
  V3 stPoint0{};
  double stBox0 = 0, stLoadY0 = 0;
  uint64_t stUpdates0 = 0;
  std::string stFail;

  double lx() const { return grid.lx(); }
  double lz() const { return grid.lz(); }

  void startScene(const app::Scene* sc) {
    scene = sc;
    if (!solver || sc->footbridge != solverIsFB) {  // the footbridge and the other scenes need different solvers
      renderer.reset();
      solver.reset();
      gpu.waitIdle();
      solver = std::make_unique<topopt::Solver>(gpu.device, grid, app::solverParams(*sc));
      solverIsFB = sc->footbridge;
      createRenderer();
    }
    solver->setParams(app::solverParams(*sc, solver->params()));
    solver->setScene(sc->supports);
    pendingLoad = false; pendingFB = false; drag = {}; hover = -1;
    if (sc->footbridge) {
      fb.emplace();
      fb->cfg = app::defaultFootbridgeConfig(lx(), lz());
      fb->rebuild(grid.ny);
      solver->setPrimitives(fb->prims, {.ribbonLoad = true, .totalF = fb->cfg.totalF});
    } else {
      fb.reset();
      solver->clearRegions();
      load = sc->load;
      solver->setLoad(load);
    }
    solver->init();
    cam = sc->cam;
    updates = 0; acc = 0; needVolume = true; readyAt = -1;
  }

  void createSolver() {
    grid = {2 * n, n, n};
    renderer.reset();
    solver.reset();
    cEst = rEst = -1; kf = args.k > 0 ? args.k : 1;
    startScene(scene);
  }

  void createRenderer() {
    // the march costs per pixel, so the internal resolution is capped at ~1 megapixel and the image is upscaled
    const double s = std::min(1.0, std::sqrt(args.maxpix / (double(fbW) * fbH)));
    rW = std::max(64u, uint32_t(std::lround(fbW * s))); rH = std::max(36u, uint32_t(std::lround(fbH * s)));
    topopt::RendererOptions ro;
    ro.width = rW; ro.height = rH;
    ro.look = classic ? topopt::RendererOptions::Look::Classic : topopt::RendererOptions::Look::Studio;
    renderer = std::make_unique<topopt::Renderer>(gpu.device, grid, solver->phi(), ro);
    wgpu::TextureDescriptor td;
    td.size = {rW, rH, 1};
    td.format = wgpu::TextureFormat::RGBA8Unorm;
    td.usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding;
    image = gpu.device.CreateTexture(&td);
    imageView = image.CreateView();
    wgpu::BindGroupEntry e[2];
    e[0].binding = 0; e[0].textureView = imageView;
    e[1].binding = 1; e[1].sampler = linear;
    wgpu::BindGroupDescriptor bd;
    bd.layout = upscale.GetBindGroupLayout(0);
    bd.entryCount = 2; bd.entries = e;
    upscaleBG = gpu.device.CreateBindGroup(&bd);
    needVolume = true;
  }

  void configureSurface() {
    int w = 0, h = 0;
    glfwGetFramebufferSize(window, &w, &h);
    fbW = uint32_t(std::max(1, w)); fbH = uint32_t(std::max(1, h));
    wgpu::SurfaceConfiguration cfg;
    cfg.device = gpu.device;
    cfg.format = format;
    cfg.width = fbW; cfg.height = fbH;
    cfg.presentMode = args.present == "mailbox" ? wgpu::PresentMode::Mailbox : args.present == "immediate" ? wgpu::PresentMode::Immediate : wgpu::PresentMode::Fifo;
    cfg.alphaMode = wgpu::CompositeAlphaMode::Opaque;
    surface.Configure(&cfg);
    const float u[4] = {float(fbW), float(fbH), 0, 0};
    gpu.device.GetQueue().WriteBuffer(overlayU, 0, u, sizeof u);
  }

  wgpu::ShaderModule module(const char* code) {
    wgpu::ShaderSourceWGSL src;
    src.code = code;
    wgpu::ShaderModuleDescriptor d;
    d.nextInChain = &src;
    return gpu.device.CreateShaderModule(&d);
  }

  void createPipelines() {
    wgpu::SamplerDescriptor sd;
    sd.magFilter = sd.minFilter = wgpu::FilterMode::Linear;
    linear = gpu.device.CreateSampler(&sd);
    {
      wgpu::ShaderModule m = module(kUpscaleWGSL);
      wgpu::ColorTargetState target;
      target.format = format;
      wgpu::FragmentState fs;
      fs.module = m; fs.entryPoint = "fs"; fs.targetCount = 1; fs.targets = &target;
      wgpu::RenderPipelineDescriptor pd;
      pd.vertex.module = m; pd.vertex.entryPoint = "vs";
      pd.fragment = &fs;
      upscale = gpu.device.CreateRenderPipeline(&pd);
    }
    {
      wgpu::ShaderModule m = module(kOverlayWGSL);
      wgpu::BlendState blend;
      blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha; blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
      blend.alpha.srcFactor = wgpu::BlendFactor::One; blend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
      wgpu::ColorTargetState target;
      target.format = format; target.blend = &blend;
      wgpu::FragmentState fs;
      fs.module = m; fs.entryPoint = "fs"; fs.targetCount = 1; fs.targets = &target;
      wgpu::VertexAttribute attrs[2];
      attrs[0].format = wgpu::VertexFormat::Float32x2; attrs[0].offset = 0; attrs[0].shaderLocation = 0;
      attrs[1].format = wgpu::VertexFormat::Float32x4; attrs[1].offset = 8; attrs[1].shaderLocation = 1;
      wgpu::VertexBufferLayout vb;
      vb.arrayStride = sizeof(OverlayVertex); vb.attributeCount = 2; vb.attributes = attrs;
      wgpu::RenderPipelineDescriptor pd;
      pd.vertex.module = m; pd.vertex.entryPoint = "vs"; pd.vertex.bufferCount = 1; pd.vertex.buffers = &vb;
      pd.fragment = &fs;
      overlay = gpu.device.CreateRenderPipeline(&pd);
      wgpu::BufferDescriptor ud;
      ud.size = 16; ud.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
      overlayU = gpu.device.CreateBuffer(&ud);
      wgpu::BindGroupEntry e;
      e.binding = 0; e.buffer = overlayU;
      wgpu::BindGroupDescriptor bd;
      bd.layout = overlay.GetBindGroupLayout(0); bd.entryCount = 1; bd.entries = &e;
      overlayBG = gpu.device.CreateBindGroup(&bd);
    }
    if (gpu.timestamps) {
      wgpu::QuerySetDescriptor qd;
      qd.type = wgpu::QueryType::Timestamp; qd.count = 2;
      qs = gpu.device.CreateQuerySet(&qd);
      wgpu::BufferDescriptor bd;
      bd.size = 16; bd.usage = wgpu::BufferUsage::QueryResolve | wgpu::BufferUsage::CopySrc;
      qResolve = gpu.device.CreateBuffer(&bd);
      for (int i = 0; i < 4; i++) {
        TsRead t;
        wgpu::BufferDescriptor rd;
        rd.size = 16; rd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        t.buf = gpu.device.CreateBuffer(&rd);
        tsPool.push_back(std::move(t));
      }
    }
  }

  // ---- camera basis (as the renderer's setView) and projection to window pixels
  struct Basis { V3 eye, fw, rt, up; double t, W, H; };
  Basis camBasis() const {
    const V3 tgt = cam.target ? *cam.target : V3{lx() / 2, 0.45, lz() / 2};
    const double c = std::cos(cam.el);
    const V3 eye{tgt[0] + cam.dist * c * std::sin(cam.az), tgt[1] + cam.dist * std::sin(cam.el), tgt[2] + cam.dist * c * std::cos(cam.az)};
    const V3 fw = nrm(sub(tgt, eye)), rt = nrm(cross(fw, {0, 1, 0})), up = cross(rt, fw);
    return {eye, fw, rt, up, std::tan(cam.fov * 3.141592653589793 / 360), double(fbW), double(fbH)};
  }
  static bool project(const Basis& B, const V3& p, double& x, double& y) {
    const V3 q = sub(p, B.eye);
    const double z = dot(q, B.fw);
    if (z < 1e-3) return false;
    x = (dot(q, B.rt) / (z * B.t * B.W / B.H) + 1) / 2 * B.W;
    y = (1 - dot(q, B.up) / (z * B.t)) / 2 * B.H;
    return true;
  }
  static V3 rayDir(const Basis& B, double x, double y) {
    return add(B.fw, add(mul(B.rt, (x / B.W * 2 - 1) * B.t * B.W / B.H), mul(B.up, (1 - y / B.H * 2) * B.t)));
  }
  V3 loadPoint() const { return {load.cx * lx(), load.cy, load.cz * lz()}; }

  // ---- load gizmo: three axis arrows (drag along x, y, z) and a center handle (drag in the view plane)
  struct Axis { V3 d; Color color; double vx = 0, vy = 0, L = 0, ux = 0, uy = 0, vis = 0, tipX = 0, tipY = 0; };
  struct Gizmo { bool ok = false; Basis B; V3 p; double cx = 0, cy = 0; Axis axes[3]; };
  double ui() const { return std::max(1.0, fbH / 720.0); }  // size of the handles relative to a 720p window
  Gizmo gizmoGeom() const {
    Gizmo G;
    G.B = camBasis(); G.p = loadPoint();
    if (!project(G.B, G.p, G.cx, G.cy)) return G;
    G.ok = true;
    const Color colors[3] = {{0.82f, 0.27f, 0.24f, 1}, {0.23f, 0.60f, 0.29f, 1}, {0.16f, 0.47f, 0.84f, 1}};
    for (int a = 0; a < 3; a++) {
      Axis& ax = G.axes[a];
      ax.d = {a == 0 ? 1.0 : 0.0, a == 1 ? 1.0 : 0.0, a == 2 ? 1.0 : 0.0};
      ax.color = colors[a];
      double qx, qy;
      if (!project(G.B, add(G.p, mul(ax.d, 0.05)), qx, qy)) continue;
      ax.vx = (qx - G.cx) / 0.05; ax.vy = (qy - G.cy) / 0.05;  // pixels per domain unit along the axis
      ax.L = std::hypot(ax.vx, ax.vy);
      if (ax.L < 1e-9) continue;
      ax.vis = std::min(1.0, ax.L / (120 * ui()));  // axes pointing at the viewer fade out
      ax.ux = ax.vx / ax.L; ax.uy = ax.vy / ax.L;
      ax.tipX = G.cx + ax.ux * 78 * ui(); ax.tipY = G.cy + ax.uy * 78 * ui();
    }
    return G;
  }
  int hitGizmo(double x, double y, Gizmo& G) const {
    G = gizmoGeom();
    if (!G.ok) return -1;
    if (std::hypot(x - G.cx, y - G.cy) <= 12 * ui()) return 3;
    int best = -1;
    double bd = 9 * ui();
    for (int a = 0; a < 3; a++) {
      const Axis& ax = G.axes[a];
      if (ax.vis < 0.3) continue;
      const double dx = ax.tipX - G.cx, dy = ax.tipY - G.cy;
      const double tt = std::max(0.0, std::min(1.0, ((x - G.cx) * dx + (y - G.cy) * dy) / (dx * dx + dy * dy)));
      const double dd = std::hypot(x - G.cx - tt * dx, y - G.cy - tt * dy);
      if (dd < bd && tt > 0.15) { bd = dd; best = a; }
    }
    return best;
  }
  // footbridge handles: the inner control points of the spline and the centre of the clearance box
  struct FbHandle { int id; V3 p; double x, y, z; };
  std::vector<FbHandle> fbHandles(const Basis& B) const {
    std::vector<FbHandle> hs;
    auto add1 = [&](int id, const V3& p) {
      FbHandle h{id, p, 0, 0, dot(sub(p, B.eye), B.fw)};
      if (project(B, p, h.x, h.y)) hs.push_back(h);
    };
    for (size_t i = 1; i + 1 < fb->cfg.points.size(); i++) add1(10 + int(i), fb->cfg.points[i]);
    if (fb->cfg.clearBox.enabled) add1(100, {fb->cfg.clearBox.cx, fb->cfg.clearBox.cy, fb->cfg.clearBox.cz});
    return hs;
  }
  int hitFootbridge(double x, double y, V3& p) const {
    int best = -1;
    double bz = 1e30;
    for (const FbHandle& h : fbHandles(camBasis())) {
      if (std::hypot(x - h.x, y - h.y) <= 16 * ui() && h.z < bz) { bz = h.z; best = h.id; p = h.p; }
    }
    return best;
  }
  void buildFootbridgeUI(Shapes& sh) const {
    const Basis B = camBasis();
    const double s = ui();
    auto pt = [&](const V3& p, double& x, double& y) { return project(B, p, x, y); };
    // distributed load: thin arrows pointing down onto the deck
    for (const auto& ar : fb->glyph.arrows) {
      double tx, ty, ux, uy;
      if (!pt(ar.tip, tx, ty) || !pt(ar.tail, ux, uy)) continue;
      const double dx = tx - ux, dy = ty - uy, len = std::hypot(dx, dy);
      if (len < 2) continue;
      const double ex = dx / len, ey = dy / len, head = std::max(4.5 * s, std::min(len * 0.45, 0.26 * len)), hw = head * 0.36;
      const Color c{0.75f, 0.36f, 0.34f, float(0.8 * ar.alpha)};
      sh.line(ux, uy, tx - ex * head, ty - ey * head, 1.35 * s, c);
      sh.tri(tx, ty, tx - ex * head - ey * hw, ty - ey * head + ex * hw, tx - ex * head + ey * hw, ty - ey * head - ex * hw, c);
    }
    // the deck's centerline: white underlay, blue line
    for (int pass = 0; pass < 2; pass++) {
      for (size_t i = 0; i + 1 < fb->samples.size(); i++) {
        double x0, y0, x1, y1;
        if (pt(fb->samples[i], x0, y0) && pt(fb->samples[i + 1], x1, y1))
          sh.line(x0, y0, x1, y1, (pass == 0 ? 4.6 : 2.2) * s, pass == 0 ? Color{1, 1, 1, 0.72f} : Color{0.10f, 0.38f, 0.78f, 0.9f});
      }
    }
    for (size_t i : {size_t(0), fb->cfg.points.size() - 1}) {  // fixed ends
      double x, y;
      if (pt(fb->cfg.points[i], x, y)) { sh.disc(x, y, 5 * s, {0.37f, 0.38f, 0.42f, 1}); sh.disc(x, y, 3.5 * s, {0.92f, 0.93f, 0.94f, 1}); }
    }
    std::vector<FbHandle> hs = fbHandles(B);
    std::sort(hs.begin(), hs.end(), [](const FbHandle& a, const FbHandle& b) { return a.z > b.z; });
    for (const FbHandle& h : hs) {
      const bool box = h.id == 100;
      const bool active = (drag.kind == 4 && 10 + drag.index == h.id) || (drag.kind == 5 && box), hov = drag.kind == 0 && hover == h.id;
      const Color accent = box ? Color{0.90f, 0.38f, 0.09f, 1} : Color{0.16f, 0.47f, 0.84f, 1};
      const double r = (8 + (active ? 2 : hov ? 1.2 : 0)) * s;
      if (active || hov) sh.disc(h.x, h.y, r + (active ? 6 : 4) * s, {accent.r, accent.g, accent.b, active ? 0.35f : 0.22f});
      sh.disc(h.x, h.y, r + 1.5 * s, active ? Color{1, 1, 1, 1} : (box ? Color{0.76f, 0.30f, 0.06f, 1} : Color{0.11f, 0.11f, 0.12f, 1}));
      sh.disc(h.x, h.y, r, active ? accent : (box ? Color{1, 0.96f, 0.92f, 1} : Color{1, 1, 1, 1}));
    }
  }
  void buildGizmo(Shapes& sh) const {
    if (!solver || !solver->ready()) return;
    if (fb) { buildFootbridgeUI(sh); return; }
    const Gizmo G = gizmoGeom();
    if (!G.ok) return;
    const double s = ui();
    const int active = drag.kind == 2 ? int(std::lround(drag.d[0] * 0 + drag.d[1] * 1 + drag.d[2] * 2)) : drag.kind == 3 ? 3 : hover;
    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int a, int b) { return G.axes[a].vis < G.axes[b].vis; });
    for (int pass = 0; pass < 2; pass++) {  // white outlines first, so the handles stay readable over the structure
      for (int a : order) {
        const Axis& ax = G.axes[a];
        if (ax.vis <= 0.05) continue;
        const bool on = active == a;
        const double head = 12 * s, w = (on ? 7.5 : 6) * s, lw = (on ? 4 : 3) * s;
        const double bx = ax.tipX - ax.ux * head, by = ax.tipY - ax.uy * head;
        const double sx = G.cx + ax.ux * 10 * s, sy = G.cy + ax.uy * 10 * s;
        Color c = pass == 0 ? Color{1, 1, 1, 0.9f * float(ax.vis)} : Color{ax.color.r, ax.color.g, ax.color.b, float(ax.vis)};
        const double grow = pass == 0 ? 1.5 * s : 0;
        sh.line(sx, sy, bx, by, lw + 2 * grow, c);
        sh.tri(ax.tipX + ax.ux * grow * 2, ax.tipY + ax.uy * grow * 2, bx - ax.uy * (w + grow) - ax.ux * grow, by + ax.ux * (w + grow) - ax.uy * grow,
               bx + ax.uy * (w + grow) - ax.ux * grow, by - ax.ux * (w + grow) - ax.uy * grow, c);
      }
    }
    const double r = (active == 3 ? 10 : 8) * s;
    sh.disc(G.cx, G.cy, r + 2 * s, {0.11f, 0.11f, 0.12f, 1});
    sh.disc(G.cx, G.cy, r, {1, 1, 1, active == 3 ? 1.0f : 0.92f});
  }
  void moveLoadTo(const V3& p) {
    load.cx = std::min(1.0, std::max(0.03, p[0] / lx()));
    load.cy = std::min(1.0, std::max(0.02, p[1]));
    load.cz = std::min(1.0, std::max(0.0, p[2] / lz()));
    pendingLoad = true;
  }

  // ---- input
  void cursorPixels(double& x, double& y) const {
    if (fakeCursor) { x = (*fakeCursor)[0]; y = (*fakeCursor)[1]; return; }
    int ww = 1, wh = 1;
    glfwGetWindowSize(window, &ww, &wh);
    glfwGetCursorPos(window, &x, &y);
    x *= double(fbW) / std::max(1, ww); y *= double(fbH) / std::max(1, wh);
  }
  void onMouseButton(int button, int action) {
    if (button != GLFW_MOUSE_BUTTON_LEFT) return;
    if (action == GLFW_RELEASE) { drag.kind = 0; return; }
    double x, y;
    cursorPixels(x, y);
    drag = {};
    drag.lastX = x; drag.lastY = y;
    if (fb) {  // spline handles and the clearance box; anything else orbits
      V3 p{};
      const int h = solver && solver->ready() ? hitFootbridge(x, y, p) : -1;
      if (h < 0) { drag.kind = 1; return; }
      drag.p0 = p;
      if (h == 100) drag.kind = 5; else { drag.kind = 4; drag.index = h - 10; }
      return;
    }
    Gizmo G;
    const int h = solver && solver->ready() ? hitGizmo(x, y, G) : -1;
    if (h < 0) { drag.kind = 1; return; }
    drag.p0 = G.p; drag.m0x = x; drag.m0y = y;
    if (h == 3) drag.kind = 3;
    else { drag.kind = 2; drag.d = G.axes[h].d; drag.vx = G.axes[h].vx; drag.vy = G.axes[h].vy; }
  }
  void onCursor() {
    double x, y;
    cursorPixels(x, y);
    if (drag.kind == 0) {
      Gizmo G;
      V3 p{};
      if (!solver || !solver->ready()) hover = -1;
      else hover = fb ? hitFootbridge(x, y, p) : hitGizmo(x, y, G);
    } else if (drag.kind == 4 || drag.kind == 5) {  // in the plane through the start point, facing the camera
      const Basis B = camBasis();
      const V3 dir = rayDir(B, x, y);
      const V3 p = add(B.eye, mul(dir, dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw)));
      if (drag.kind == 4) fb->movePoint(size_t(drag.index), p, lx(), lz()); else fb->moveBox(p, lx(), lz());
      fb->rebuild(grid.ny);
      pendingFB = true;
    } else if (drag.kind == 1) {
      const double s = 3.2 / fbW;
      cam.az -= (x - drag.lastX) * s;
      cam.el = std::min(1.45, std::max(-0.3, cam.el + (y - drag.lastY) * s));
      drag.lastX = x; drag.lastY = y;
    } else if (drag.kind == 3) {  // stay in the plane through the start point, facing the camera
      const Basis B = camBasis();
      const V3 dir = rayDir(B, x, y);
      const double tt = dot(sub(drag.p0, B.eye), B.fw) / dot(dir, B.fw);
      moveLoadTo(add(B.eye, mul(dir, tt)));
    } else {  // along one axis: the mouse motion projected on the axis' screen direction
      const double s = ((x - drag.m0x) * drag.vx + (y - drag.m0y) * drag.vy) / (drag.vx * drag.vx + drag.vy * drag.vy);
      moveLoadTo(add(drag.p0, mul(drag.d, s)));
    }
  }
  void onScroll(double dy) { cam.dist = std::min(8.0, std::max(1.4, cam.dist * std::exp(-dy * 0.1))); }
  void onKey(int key) {
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, 1);
    else if (key == GLFW_KEY_SPACE) running = !running;
    else if (key == GLFW_KEY_R) startScene(scene);
    else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_4) startScene(&app::scenes()[size_t(key - GLFW_KEY_1)]);
    else if (key == GLFW_KEY_G) {
      const uint32_t sizes[] = {64, 128, 192, 256};
      size_t i = 0;
      while (i < 4 && sizes[i] != n) i++;
      n = sizes[(i + 1) % 4];
      createSolver();
    } else if (key == GLFW_KEY_L) { classic = !classic; createRenderer(); }
  }

  // ---- scheduler: ms = GPU time of a frame that ran k updates and rendered
  void adaptUpdates(double ms, uint32_t k) {
    if (!(ms > 0) || ms > 500) return;
    if (readyAt >= 0) gpuMs.push_back(ms);
    if (k == 0) { rEst = rEst < 0 ? ms : 0.9 * rEst + 0.1 * ms; return; }
    const double c = std::max(0.1, (ms - (rEst < 0 ? 1 : rEst)) / k);
    cEst = cEst < 0 ? c : 0.9 * cEst + 0.1 * c;
    if (args.k <= 0) kf = std::min(16.0, std::max(1.0, (budget - (rEst < 0 ? 1 : rEst)) / cEst));
  }

  void frame() {
    gpu.instance.ProcessEvents();
    solver->update();
    for (TsRead& t : tsPool) {
      if (*t.state != 2) continue;
      const int64_t* p = static_cast<const int64_t*>(t.buf.GetConstMappedRange(0, 16));
      const double ms = p ? double(p[1] - p[0]) / 1e6 : 0;
      t.buf.Unmap();
      *t.state = 0;
      adaptUpdates(ms, t.k);
    }
    const double now = glfwGetTime();
    const bool ready = solver->ready();
    if (ready && readyAt < 0) { readyAt = now; lastFrameT = -1; frameMs.clear(); gpuMs.clear(); reportUpdates0 = updates; }
    if (ready && pendingLoad) { solver->setLoad(load); pendingLoad = false; needVolume = true; }
    if (ready && fb && pendingFB) {  // moved handles: the new regions are evaluated at the start of this frame's update
      solver->setPrimitives(fb->prims, {.ribbonLoad = true, .totalF = fb->cfg.totalF});
      pendingFB = false; needVolume = true;
    }

    wgpu::SurfaceTexture st;
    surface.GetCurrentTexture(&st);
    if (st.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal && st.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal) {
      if (++surfaceFailures == 300) std::fprintf(stderr, "the surface gives no texture (status %d); still trying\n", int(st.status));
      configureSurface();
      return;
    }
    surfaceFailures = 0;
    uint32_t kUsed = 0;
    if (ready && running) { acc += kf; kUsed = uint32_t(std::floor(acc)); acc -= kUsed; }
    wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
    TsRead* ts = nullptr;
    if (qs && ready && running) for (TsRead& t : tsPool) if (*t.state == 0) { ts = &t; break; }
    if (ts) {
      wgpu::PassTimestampWrites tw;
      tw.querySet = qs; tw.beginningOfPassWriteIndex = 0;
      wgpu::ComputePassDescriptor d;
      d.timestampWrites = &tw;
      enc.BeginComputePass(&d).End();
    }
    solver->encodeControls(enc);
    for (uint32_t k = 0; k < kUsed; k++) solver->encodeStep(enc);
    solver->encodeShow(enc);
    renderer->setView(cam, load, scene->supports, fb ? fb->viewExtras(drag.kind == 5 || (drag.kind == 0 && hover == 100)) : topopt::ViewExtras{});
    // the volume (display bytes, gradient, bricks, pyramid) is rebuilt only when phi changed; camera-only frames just march
    renderer->encodeToStorage(enc, imageView, wgpu::TextureFormat::RGBA8Unorm, kUsed > 0 || needVolume);
    needVolume = false;
    if (ts) {
      wgpu::PassTimestampWrites tw;
      tw.querySet = qs; tw.endOfPassWriteIndex = 1;
      wgpu::ComputePassDescriptor d;
      d.timestampWrites = &tw;
      enc.BeginComputePass(&d).End();
      enc.ResolveQuerySet(qs, 0, 2, qResolve, 0);
      enc.CopyBufferToBuffer(qResolve, 0, ts->buf, 0, 16);
    }
    Shapes sh;
    buildGizmo(sh);
    if (!sh.v.empty()) {
      const uint64_t bytes = sh.v.size() * sizeof(OverlayVertex);
      if (bytes > overlayCap) {
        wgpu::BufferDescriptor bd;
        bd.size = overlayCap = std::max<uint64_t>(bytes, 1 << 16);
        bd.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst;
        overlayVB = gpu.device.CreateBuffer(&bd);
      }
      gpu.device.GetQueue().WriteBuffer(overlayVB, 0, sh.v.data(), bytes);
    }
    {
      wgpu::RenderPassColorAttachment ca;
      ca.view = st.texture.CreateView();
      ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Store;
      ca.clearValue = {0, 0, 0, 1};
      wgpu::RenderPassDescriptor rd;
      rd.colorAttachmentCount = 1; rd.colorAttachments = &ca;
      wgpu::RenderPassEncoder p = enc.BeginRenderPass(&rd);
      p.SetPipeline(upscale); p.SetBindGroup(0, upscaleBG); p.Draw(3);
      if (!sh.v.empty()) {
        p.SetPipeline(overlay); p.SetBindGroup(0, overlayBG);
        p.SetVertexBuffer(0, overlayVB, 0, sh.v.size() * sizeof(OverlayVertex));
        p.Draw(uint32_t(sh.v.size()));
      }
      p.End();
    }
    wgpu::CommandBuffer cb = enc.Finish();
    gpu.device.GetQueue().Submit(1, &cb);
    if (ts) {
      ts->k = kUsed;
      *ts->state = 1;
      std::shared_ptr<int> state = ts->state;
      ts->buf.MapAsync(wgpu::MapMode::Read, 0, 16, wgpu::CallbackMode::AllowSpontaneous,
                       [state](wgpu::MapAsyncStatus s, wgpu::StringView) { *state = s == wgpu::MapAsyncStatus::Success ? 2 : 0; });
    }
    surface.Present();

    frames++; updates += kUsed; updCount += kUsed;
    const double tEnd = glfwGetTime();
    if (readyAt >= 0) { if (lastFrameT >= 0) frameMs.push_back((tEnd - lastFrameT) * 1000); lastFrameT = tEnd; }
    if (tEnd - fpsT0 > 0.5) {
      const double dt = tEnd - fpsT0;
      fps = frames / dt; updRate = updCount / dt;
      frames = 0; updCount = 0; fpsT0 = tEnd;
      // the budget shrinks when frames get dropped and grows back otherwise
      if (ready && running && args.k <= 0 && refresh > 0) {
        if (fps < 0.92 * refresh) budget = std::max(std::min(6.0, args.budget), budget * 0.9);
        else if (fps > 0.97 * refresh) budget = std::min(args.budget, budget + 0.25);
      }
      solver->requestStats();
      char title[256];
      const topopt::Stats& s = solver->stats();
      if (!ready) std::snprintf(title, sizeof title, "topopt - %s %ux%ux%u - setting up...", scene->name.c_str(), grid.nx, grid.ny, grid.nz);
      else std::snprintf(title, sizeof title, "topopt - %s %ux%ux%u - %s%.0f frames/s, %.0f updates/s, update %llu, %.1f%% material", scene->name.c_str(), grid.nx,
                         grid.ny, grid.nz, running ? "" : "paused, ", fps, updRate, (unsigned long long)updates, 100 * s.volFrac);
      glfwSetWindowTitle(window, title);
    }
  }

  // --selftest, once per frame: -1 while it runs, then 0 (passed) or 1
  int selfTest() {
    if (!solver || !solver->ready()) return -1;
    const int f = ++stFrame;
    const double s = ui();
    auto press = [&](double x, double y, int kind) {
      fakeCursor = {x, y};
      onCursor();
      onMouseButton(GLFW_MOUSE_BUTTON_LEFT, GLFW_PRESS);
      if (drag.kind != kind) stFail += " a press on a handle started drag kind " + std::to_string(drag.kind) + " instead of " + std::to_string(kind) + ";";
    };
    auto moveBy = [&](double dx, double dy) { if (!fakeCursor) return; (*fakeCursor)[0] += dx; (*fakeCursor)[1] += dy; onCursor(); };
    auto release = [&] { onMouseButton(GLFW_MOUSE_BUTTON_LEFT, GLFW_RELEASE); fakeCursor.reset(); };
    auto pressHandle = [&](int id, int kind) {
      for (const FbHandle& h : fbHandles(camBasis())) if (h.id == id) { press(h.x, h.y, kind); return; }
      stFail += " handle " + std::to_string(id) + " is not on screen;";
    };
    if (f == 60) stUpdates0 = updates;
    if (fb) {  // control point 3 up and sideways, then the clearance box
      if (f == 60) { stPoint0 = fb->cfg.points[3]; stBox0 = fb->cfg.clearBox.cz; pressHandle(13, 4); }
      else if (f > 60 && f <= 72) moveBy(2 * s, -5 * s);
      else if (f == 73) release();
      else if (f == 90) pressHandle(100, 5);
      else if (f > 90 && f <= 102) moveBy(12 * s, -6 * s);
      else if (f == 103) release();
    } else {   // the load down along the gizmo's vertical arrow
      if (f == 60) { stLoadY0 = load.cy; const Gizmo G = gizmoGeom(); press(G.cx + 0.7 * (G.axes[1].tipX - G.cx), G.cy + 0.7 * (G.axes[1].tipY - G.cy), 2); }
      else if (f > 60 && f <= 72) moveBy(0, 5 * s);
      else if (f == 73) release();
    }
    if (f == 150) solver->requestStats();
    if (f < 200) return -1;
    const topopt::Stats& st = solver->stats();
    std::printf("selftest %s %ux%ux%u: ", scene->key.c_str(), grid.nx, grid.ny, grid.nz);
    if (fb) {
      const V3& q = fb->cfg.points[3];
      std::printf("control point 3 (%.3f, %.3f, %.3f) -> (%.3f, %.3f, %.3f), clearance box cz %.3f -> %.3f, ", stPoint0[0], stPoint0[1], stPoint0[2], q[0], q[1], q[2],
                  stBox0, fb->cfg.clearBox.cz);
      if (q == stPoint0) stFail += " the control point did not move;";
      if (fb->cfg.clearBox.cz == stBox0) stFail += " the clearance box did not move;";
    } else {
      std::printf("load height %.3f -> %.3f, ", stLoadY0, load.cy);
      if (load.cy == stLoadY0) stFail += " the load did not move;";
    }
    std::printf("%llu updates since the first drag, J %.4f, %.2f%% material\n", (unsigned long long)(updates - stUpdates0), st.J, 100 * st.volFrac);
    if (!(updates > stUpdates0)) stFail += " no updates;";
    if (!(solver->statsSerial() > 0 && std::isfinite(st.J) && st.volFrac > 0.005 && st.volFrac < 0.6)) stFail += " implausible statistics;";
    std::printf("selftest %s\n", stFail.empty() ? "passed" : ("FAILED:" + stFail).c_str());
    return stFail.empty() ? 0 : 1;
  }

  void report() const {
    auto pct = [](std::vector<double> v, double q) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(q * double(v.size())))]; };
    const double span = lastFrameT - readyAt;
    double sum = 0;
    for (double m : frameMs) sum += m;
    const GLFWvidmode* vm = glfwGetVideoMode(glfwGetPrimaryMonitor());
    std::printf("pacing: %s %ux%ux%u, window %ux%u (render %ux%u), display %dx%d @ %d Hz (%s), %s\n", scene->key.c_str(), grid.nx, grid.ny, grid.nz, fbW, fbH, rW, rH,
                vm ? vm->width : 0, vm ? vm->height : 0, vm ? vm->refreshRate : 0, glfwGetPlatform() == GLFW_PLATFORM_WAYLAND ? "Wayland" : "X11",
                gpu.adapterName.c_str());
    std::printf("  %.1f s after init: %zu frames = %.1f frames/s, %llu updates = %.1f updates/s (%.2f per frame)\n", span, frameMs.size(),
                frameMs.empty() ? 0.0 : 1000.0 * double(frameMs.size()) / sum, (unsigned long long)(updates - reportUpdates0),
                double(updates - reportUpdates0) / std::max(1e-9, span), double(updates - reportUpdates0) / std::max<size_t>(1, frameMs.size()));
    std::printf("  frame interval ms: median %.2f, p95 %.2f, p99 %.2f, max %.2f\n", pct(frameMs, 0.5), pct(frameMs, 0.95), pct(frameMs, 0.99), pct(frameMs, 1.0));
    std::printf("  GPU ms per frame (updates + render, timestamp queries): median %.2f, p95 %.2f, min %.2f (%zu samples); scheduler: %.2f ms/update estimated, budget %.1f ms\n",
                pct(gpuMs, 0.5), pct(gpuMs, 0.95), pct(gpuMs, 0.0), gpuMs.size(), cEst, budget);
  }
};

int run(const Args& args) {
  App app;
  app.args = args;
  app.scene = app::findScene(app.args.scene);
  if (!app.scene) { std::fprintf(stderr, "unknown scene %s\n", app.args.scene.c_str()); return 2; }
  app.n = app.args.n;
  app.budget = app.args.budget;
  app.cam.az = 0.75; app.cam.fov = 32;
  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  GLFWmonitor* monitor = app.args.fullscreen ? glfwGetPrimaryMonitor() : nullptr;
  if (monitor) { const GLFWvidmode* vm = glfwGetVideoMode(monitor); app.args.width = uint32_t(vm->width); app.args.height = uint32_t(vm->height); }
  app.window = glfwCreateWindow(int(app.args.width), int(app.args.height), "topopt", monitor, nullptr);
  if (!app.window) throw std::runtime_error("cannot create a window");
  wgpu::Instance instance = app::createInstance();
  app.surface = createSurface(instance, app.window);
  if (!app.surface) throw std::runtime_error("cannot create a WebGPU surface for the window");
  app.gpu = app::createGpu({.instance = instance, .compatibleSurface = app.surface, .verbose = true});
  wgpu::SurfaceCapabilities caps;
  app.surface.GetCapabilities(app.gpu.adapter, &caps);
  app.format = wgpu::TextureFormat::Undefined;
  for (size_t i = 0; i < caps.formatCount; i++)  // the renderer writes display-encoded values: a non-sRGB format
    if (caps.formats[i] == wgpu::TextureFormat::BGRA8Unorm || caps.formats[i] == wgpu::TextureFormat::RGBA8Unorm) { app.format = caps.formats[i]; break; }
  if (app.format == wgpu::TextureFormat::Undefined) throw std::runtime_error("the surface offers no 8-bit unorm format");
  app.createPipelines();
  app.configureSurface();
  if (const GLFWvidmode* vm = glfwGetVideoMode(glfwGetPrimaryMonitor())) app.refresh = vm->refreshRate;

  glfwSetWindowUserPointer(app.window, &app);
  glfwSetMouseButtonCallback(app.window, [](GLFWwindow* w, int b, int action, int) { static_cast<App*>(glfwGetWindowUserPointer(w))->onMouseButton(b, action); });
  glfwSetCursorPosCallback(app.window, [](GLFWwindow* w, double, double) { static_cast<App*>(glfwGetWindowUserPointer(w))->onCursor(); });
  glfwSetScrollCallback(app.window, [](GLFWwindow* w, double, double dy) { static_cast<App*>(glfwGetWindowUserPointer(w))->onScroll(dy); });
  glfwSetKeyCallback(app.window, [](GLFWwindow* w, int key, int, int action, int) { if (action == GLFW_PRESS) static_cast<App*>(glfwGetWindowUserPointer(w))->onKey(key); });
  glfwSetFramebufferSizeCallback(app.window, [](GLFWwindow* w, int, int) {
    App* a = static_cast<App*>(glfwGetWindowUserPointer(w));
    a->configureSurface();
    if (a->solver) a->createRenderer();
  });

  app.createSolver();
  app.fpsT0 = glfwGetTime();
  int testResult = -1;
  while (!glfwWindowShouldClose(app.window)) {
    glfwPollEvents();
    app.frame();
    if (app.args.selftest) { testResult = app.selfTest(); if (testResult >= 0) break; }
    else if (app.args.report > 0 && app.readyAt >= 0 && glfwGetTime() - app.readyAt >= app.args.report) break;
  }
  if (app.args.report > 0) { app.report(); std::fflush(stdout); }
  // everything that lives on the GPU goes before the window and its display connection (App's destructor)
  app.gpu.waitIdle();
  app.renderer.reset();
  app.solver.reset();
  app.surface.Unconfigure();
  glfwSetWindowUserPointer(app.window, nullptr);
  return app.args.selftest && testResult != 0 ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  const Args args = parse(argc, argv);
  if (args.platform == "x11") glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);
  else if (args.platform == "wayland") glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_WAYLAND);
  if (!glfwInit()) { std::fprintf(stderr, "cannot initialize GLFW (no display?)\n"); return 1; }
  int rc = 1;
  try {
    rc = run(args);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  }
  glfwTerminate();
  return rc;
}
