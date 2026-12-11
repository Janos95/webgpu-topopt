// Volume renderer: host side. The shaders are cpp/shaders/render/*.wgsl.
//
// Volume prep is two compute passes plus a tiny one, with no buffer->texture copy:
//   pack    reads the solver's phi buffer directly and writes phi as bytes (optionally fused with one round of the
//           [1 2 1]/4 display blur);
//   grad    the central difference over +-2 cells is computed once per cell and stored with phi in one rgba8unorm 3D
//           texture (rgb = difference, a = phi). Trilinear filtering commutes with the difference, so one sample
//           per ray step returns phi and its gradient;
//   bricks  max of phi over each 8^3 brick plus a 1-cell halo.
// Primary rays step over empty bricks with a 3D DDA; samples stay on the lattice t0 + k*dt, and a skipped sample is
// one the marcher ignores anyway (optical depth <= 1e-4), so skipping does not change the image.
// Studio look: a transmittance pyramid (occ0/occN) for the cone-traced shadow and ambient light, and a texture of
// smooth normals (nt), built by small prep passes after the volume.
#include "topopt/renderer.h"

#include "gpu_util.h"
#include "wgsl.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <stdexcept>

namespace topopt {

using gpu::bindGroup;
using gpu::bindGroupAt;
using gpu::ceilDiv;
using gpu::Res;

namespace {

using V3 = std::array<double, 3>;

// Math.hypot as V8 computes it (scaled Kahan sum), so that the uniforms match the JavaScript renderer bit for bit
double hypot3(const V3& a) {
  double m = 0;
  for (double v : a) m = std::max(m, std::fabs(v));
  if (m == 0) return 0;
  double sum = 0, comp = 0;
  for (double v : a) {
    const double n = std::fabs(v) / m;
    const double summand = n * n - comp;
    const double prelim = sum + summand;
    comp = (prelim - sum) - summand;
    sum = prelim;
  }
  return std::sqrt(sum) * m;
}
V3 normalized(const V3& a) { const double l = hypot3(a); return {a[0] / l, a[1] / l, a[2] / l}; }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

struct ConeSet { double tan; std::vector<std::array<double, 4>> c; };  // local directions (z = normal), weights
ConeSet cones(int n) {
  switch (n) {
    case 1: return {0.8, {{0, 0, 1, 1}}};
    case 3: return {0.75, {{0, 0.766, 0.643, 1.0 / 3}, {-0.663, -0.383, 0.643, 1.0 / 3}, {0.663, -0.383, 0.643, 1.0 / 3}}};
    case 4: return {0.6, {{0, 0, 1, 0.4}, {0, 0.866, 0.5, 0.2}, {-0.75, -0.433, 0.5, 0.2}, {0.75, -0.433, 0.5, 0.2}}};
    case 6: {
      ConeSet s{0.577, {{0, 0, 1, 0.25}}};
      for (int i = 0; i < 5; i++) s.c.push_back({0.866 * std::cos(1.2566 * i), 0.866 * std::sin(1.2566 * i), 0.5, 0.15});
      return s;
    }
    default: throw std::invalid_argument("topopt::Renderer: studio.ao must be 0, 1, 3, 4 or 6");
  }
}

const char* storageFormatName(wgpu::TextureFormat f) {
  switch (f) {
    case wgpu::TextureFormat::RGBA8Unorm: return "rgba8unorm";
    case wgpu::TextureFormat::BGRA8Unorm: return "bgra8unorm";
    default: throw std::invalid_argument("topopt::Renderer: storage target must be RGBA8Unorm or BGRA8Unorm");
  }
}

enum class Stage { Compute, Fragment, Storage };

wgsl::Defines stageDefines(Stage stage, const char* format) {
  wgsl::Defines d;
  d.set("STAGE", stage == Stage::Compute ? "compute" : stage == Stage::Fragment ? "fragment" : "storage");
  if (stage == Stage::Storage) d.set("FORMAT", format);
  return d;
}

std::string studioCode(const StudioOptions& F, Stage stage, const char* format = "rgba8unorm") {
  wgsl::Defines d = stageDefines(stage, format);
  d.setFloat("STEP", F.step);
  d.set("USES_OC", F.shadows || F.ao > 0);
  d.set("SMOOTH_NORMALS", F.smoothNormals);
  d.setFloat("NORMAL_LO", F.normalLo).setFloat("NORMAL_HI", F.normalHi);
  d.set("AO", F.ao);
  if (F.ao) {
    const ConeSet cs = cones(F.ao);
    std::string list;
    for (size_t i = 0; i < cs.c.size(); i++) {
      if (i) list += ", ";
      list += "vec4f(";
      for (int k = 0; k < 4; k++) { if (k) list += ", "; list += wgsl::floatLiteral(cs.c[i][k]); }
      list += ")";
    }
    d.set("CONES", list);
    d.setFloat("CONE_K", 2 * cs.tan);
  }
  d.set("GROUND", F.ground).set("SHADOWS", F.shadows).set("TONE_AGX", F.agx);
  d.set("JITTER", F.jitter).set("PREINT", F.preint).set("DITHER", F.dither);
  return wgsl::source("render/studio.wgsl", d);
}

std::string classicCode(Stage stage, const char* format = "rgba8unorm") {
  return wgsl::source("render/march.wgsl", stageDefines(stage, format));
}

std::string marchCode(const RendererOptions& o, Stage stage, const char* format = "rgba8unorm") {
  return o.look == RendererOptions::Look::Studio ? studioCode(o.studio, stage, format) : classicCode(stage, format);
}

std::string packCode(bool blur) { return wgsl::source("render/pack.wgsl", wgsl::Defines().set("BLUR", blur)); }
std::string gradCode(bool pad0) { return wgsl::source("render/grad.wgsl", wgsl::Defines().set("PAD0", pad0)); }
std::string blurCode(int axis) { return wgsl::source("render/blur.wgsl", wgsl::Defines().set("AXIS", axis)); }

void validate(Grid g, const RendererOptions& o) {
  if (!g.nx || !g.ny || !g.nz) throw std::invalid_argument("topopt::Renderer: empty grid");
  if (g.nx % 4) throw std::invalid_argument("topopt::Renderer: nx must be a multiple of 4");
  if (o.brick % 4) throw std::invalid_argument("topopt::Renderer: brick must be a multiple of 4 (or 0)");
  if (o.smooth < 0) throw std::invalid_argument("topopt::Renderer: smooth must be >= 0");
  if (!o.width || !o.height) throw std::invalid_argument("topopt::Renderer: empty image");
  if (o.look == RendererOptions::Look::Studio && o.studio.ao) cones(o.studio.ao);
}

}  // namespace

struct Renderer::Impl {
  wgpu::Device device;
  Grid g;
  wgpu::Buffer phi;
  RendererOptions o;
  bool studio = false, usesOC = false, usesNT = false;
  uint32_t rowWords = 0;
  std::array<uint32_t, 3> bd{1, 1, 1};  // brick grid
  wgpu::Buffer VB, out, U, BR, PU, OU;
  wgpu::Texture tex, occ, ntex, itex;
  wgpu::TextureView texView, occView, ntexView, iview;
  wgpu::Sampler sampler;

  wgpu::ComputePipeline pack, grad, bricks, occ0, occN, nt, pipe;
  std::array<wgpu::ComputePipeline, 3> blur;
  std::array<wgpu::Buffer, 2> B;  // ping-pong buffers of the separable blur rounds (smooth >= 2)
  std::array<uint32_t, 3> packGroups{}, occ0Groups{};
  uint32_t blurGroups = 0;
  wgpu::BindGroup gradBG, bricksBG, occ0BG, bg;
  std::map<int, wgpu::BindGroup> packBG;                  // by source: 0 = phi, 1 = B[0], 2 = B[1]
  std::map<std::pair<int, int>, wgpu::BindGroup> blurBG;  // by (axis, source)
  std::vector<wgpu::BindGroup> occNBG, ntBG;
  std::vector<std::array<uint32_t, 3>> occNGroups, ntGroups;

  struct RenderTarget { wgpu::RenderPipeline pipe; wgpu::BindGroup bg; };
  std::map<wgpu::TextureFormat, RenderTarget> rp;  // encodeTo, by target format
  struct StorageTarget {
    wgpu::ComputePipeline pipe;
    std::vector<std::pair<wgpu::TextureView, wgpu::BindGroup>> bgs;  // most recently used first
  };
  std::map<wgpu::TextureFormat, StorageTarget> sp;  // encodeToStorage, by storage format

  std::array<float, 144> f{};
  bool haveOccKey = false, occDirty = false;
  double occSigma = 0, occPower = 0;

  wgpu::BindGroup marchBG(const wgpu::ComputePipeline& p, std::optional<Res> outRes) const { return marchBGFor(p, std::move(outRes)); }
  template <class Pipeline>
  wgpu::BindGroup marchBGFor(const Pipeline& p, std::optional<Res> outRes) const {
    std::vector<std::pair<uint32_t, Res>> e{{0, Res(U)}, {1, Res(texView)}, {2, Res(sampler)}, {4, Res(BR)}};
    if (outRes) e.emplace_back(3, *outRes);
    if (usesOC) e.emplace_back(5, Res(occView));
    if (usesNT) e.emplace_back(6, Res(ntexView));
    return bindGroupAt(device, p, std::move(e));
  }

  wgpu::ComputePassEncoder computePass(const wgpu::CommandEncoder& enc, const PassTimestamps& ts, const char* stage) const {
    wgpu::ComputePassDescriptor d;
    d.label = stage;
    if (ts) d.timestampWrites = ts(stage);
    return enc.BeginComputePass(&d);
  }

  void encodeOcc(const wgpu::CommandEncoder& enc, const PassTimestamps& ts);
  void encodeVolume(const wgpu::CommandEncoder& enc, const PassTimestamps& ts);
  void prep(const wgpu::CommandEncoder& enc, bool volume, const PassTimestamps& ts) {
    if (volume) encodeVolume(enc, ts);
    else if (occ && occDirty) encodeOcc(enc, ts);
  }
  void encodeToStorage(const wgpu::CommandEncoder& enc, const wgpu::TextureView& view, wgpu::TextureFormat format, bool volume,
                       const PassTimestamps& ts);
};

Renderer::Renderer(const wgpu::Device& device, Grid grid, const wgpu::Buffer& phi, const RendererOptions& options)
    : d_(std::make_unique<Impl>()) {
  validate(grid, options);
  Impl& r = *d_;
  r.device = device; r.g = grid; r.phi = phi; r.o = options;
  const uint32_t nx = grid.nx, ny = grid.ny, nz = grid.nz, W = options.width, H = options.height, brick = options.brick;
  const bool st = r.studio = options.look == RendererOptions::Look::Studio;
  const StudioOptions& F = options.studio;
  const uint64_t N = grid.cells();
  using BU = wgpu::BufferUsage;
  using TU = wgpu::TextureUsage;

  // VB: display volume in row layout, one byte per cell (4 cells per u32)
  r.rowWords = nx / 4;
  r.VB = gpu::buffer(device, uint64_t(r.rowWords) * 4 * ny * nz, BU::Storage | BU::CopySrc, "topopt.render.volumeBytes");
  {
    wgpu::TextureDescriptor td;
    td.label = "topopt.render.volume";
    td.size = {nx, ny, nz};
    td.dimension = wgpu::TextureDimension::e3D;
    td.format = wgpu::TextureFormat::RGBA8Unorm;
    td.usage = TU::TextureBinding | TU::StorageBinding;
    r.tex = device.CreateTexture(&td);
    r.texView = r.tex.CreateView();
  }
  {
    wgpu::SamplerDescriptor sd;
    sd.magFilter = sd.minFilter = wgpu::FilterMode::Linear;
    sd.mipmapFilter = wgpu::MipmapFilterMode::Linear;
    sd.addressModeU = sd.addressModeV = sd.addressModeW = wgpu::AddressMode::ClampToEdge;
    r.sampler = device.CreateSampler(&sd);
  }
  r.out = gpu::buffer(device, uint64_t(W) * H * 4, BU::Storage | BU::CopySrc, "topopt.render.out");
  r.U = gpu::buffer(device, 576, BU::Uniform | BU::CopyDst, "topopt.render.view");
  // brick grid: one u32 per brick, low 8 bits = ceil(255 * max of the display volume over the brick + 1-cell halo)
  if (brick) r.bd = {ceilDiv(nx, brick), ceilDiv(ny, brick), ceilDiv(nz, brick)};
  r.BR = gpu::buffer(device, uint64_t(r.bd[0]) * r.bd[1] * r.bd[2] * 4, BU::Storage | BU::CopyDst, "topopt.render.bricks");
  if (!brick) { const uint32_t full = 255; device.GetQueue().WriteBuffer(r.BR, 0, &full, 4); }
  r.PU = gpu::buffer(device, 32, BU::Uniform | BU::CopyDst, "topopt.render.prep");
  {
    const uint32_t pu[8] = {nx, ny, nz, r.rowWords, r.bd[0], r.bd[1], r.bd[2], brick ? brick : 1};
    device.GetQueue().WriteBuffer(r.PU, 0, pu, sizeof pu);
  }

  // pack: the last blur round (or a plain copy for smooth = 0) fused with quantize + pack
  const bool blur = options.smooth > 0;
  r.pack = gpu::computePipeline(device, packCode(blur), "topopt.render.pack");
  r.packGroups = blur ? std::array<uint32_t, 3>{ceilDiv(nx, 32), ceilDiv(ny, 32), ceilDiv(nz, 8)}
                      : std::array<uint32_t, 3>{ceilDiv(nx, 16), ceilDiv(ny, 8), ceilDiv(nz, 8)};
  // smooth >= 2: the first smooth-1 rounds run as separable f32 passes (allocated only then)
  if (options.smooth > 1) {
    for (auto& b : r.B) b = gpu::buffer(device, N * 4, BU::Storage, "topopt.render.blur");
    for (int ax = 0; ax < 3; ax++) r.blur[ax] = gpu::computePipeline(device, blurCode(ax), "topopt.render.blur");
    r.blurGroups = uint32_t((N + 255) / 256);
  }
  // studio: the outside of the domain counts as empty, so cut faces get normals
  r.grad = gpu::computePipeline(device, gradCode(st), "topopt.render.grad");
  r.gradBG = bindGroup(device, r.grad, {r.PU, r.VB, r.texView});
  if (brick) {
    r.bricks = gpu::computePipeline(device, wgsl::source("render/bricks.wgsl"), "topopt.render.bricks");
    r.bricksBG = bindGroup(device, r.bricks, {r.PU, r.VB, r.BR});
  }
  r.usesOC = st && (F.shadows || F.ao > 0);
  r.usesNT = st && F.smoothNormals;
  if (r.usesOC || r.usesNT) {
    // transmittance pyramid for the cone-traced shadow and ambient light: level 0 has 2-cell voxels
    const std::array<uint32_t, 3> od{nx / 2, ceilDiv(ny, 2), ceilDiv(nz, 2)};
    const uint32_t minDim = std::min({od[0], od[1], od[2]});
    const uint32_t levels = std::max(2u, std::min(7u, uint32_t(std::bit_width(minDim)) - 1));
    auto dimAt = [&](uint32_t l) {
      std::array<uint32_t, 3> v;
      for (int i = 0; i < 3; i++) v[i] = std::max(1u, ceilDiv(od[i], 1u << l));
      return v;
    };
    auto groups4 = [&](uint32_t l) {
      const auto v = dimAt(l);
      return std::array<uint32_t, 3>{ceilDiv(v[0], 4), ceilDiv(v[1], 4), ceilDiv(v[2], 4)};
    };
    wgpu::TextureDescriptor td;
    td.label = "topopt.render.transmittance";
    td.size = {od[0], od[1], od[2]};
    td.dimension = wgpu::TextureDimension::e3D;
    td.format = wgpu::TextureFormat::RGBA8Unorm;
    td.mipLevelCount = levels;
    td.usage = TU::TextureBinding | TU::StorageBinding;
    r.occ = device.CreateTexture(&td);
    r.occView = r.occ.CreateView();
    r.OU = gpu::buffer(device, 16, BU::Uniform | BU::CopyDst, "topopt.render.opacity");
    auto level = [](const wgpu::Texture& t, uint32_t l) {
      wgpu::TextureViewDescriptor vd;
      vd.baseMipLevel = l;
      vd.mipLevelCount = 1;
      return t.CreateView(&vd);
    };
    r.occ0 = gpu::computePipeline(device, wgsl::source("render/occ0.wgsl"), "topopt.render.occ0");
    r.occ0BG = bindGroup(device, r.occ0, {r.PU, r.VB, level(r.occ, 0), r.OU});
    r.occ0Groups = {ceilDiv(nx, 32), ceilDiv(od[1], 8), ceilDiv(od[2], 4)};
    r.occN = gpu::computePipeline(device, wgsl::source("render/occn.wgsl"), "topopt.render.occN");
    for (uint32_t l = 1; l < levels; l++) {
      r.occNBG.push_back(bindGroup(device, r.occN, {level(r.occ, l - 1), level(r.occ, l)}));
      r.occNGroups.push_back(groups4(l));
    }
    if (r.usesNT) {
      // smooth normals: gradient of the mean phi of 4-cell (and coarser) voxels, from the pyramid's alpha channel
      const uint32_t nl = std::min(3u, levels - 1);
      const auto d1 = dimAt(1);
      wgpu::TextureDescriptor nd;
      nd.label = "topopt.render.normals";
      nd.size = {d1[0], d1[1], d1[2]};
      nd.dimension = wgpu::TextureDimension::e3D;
      nd.format = wgpu::TextureFormat::RGBA16Float;
      nd.mipLevelCount = nl;
      nd.usage = TU::TextureBinding | TU::StorageBinding;
      r.ntex = device.CreateTexture(&nd);
      r.ntexView = r.ntex.CreateView();
      r.nt = gpu::computePipeline(device, wgsl::source("render/nt.wgsl"), "topopt.render.nt");
      for (uint32_t j = 0; j < nl; j++) {
        r.ntBG.push_back(bindGroup(device, r.nt, {level(r.occ, j + 1), level(r.ntex, j)}));
        r.ntGroups.push_back(groups4(j + 1));
      }
    }
  }
  r.pipe = gpu::computePipeline(device, marchCode(options, Stage::Compute), "topopt.render.march");
  r.bg = r.marchBG(r.pipe, Res(r.out));
}

Renderer::~Renderer() = default;
Renderer::Renderer(Renderer&&) noexcept = default;
Renderer& Renderer::operator=(Renderer&&) noexcept = default;

uint32_t Renderer::width() const { return d_->o.width; }
uint32_t Renderer::height() const { return d_->o.height; }
const RendererOptions& Renderer::options() const { return d_->o; }
const wgpu::Buffer& Renderer::output() const { return d_->out; }
std::span<const float> Renderer::viewUniforms() const { return d_->f; }

void Renderer::setView(const Camera& cam, const Load& load, std::span<const Support> supports, const ViewExtras& extras) {
  Impl& r = *d_;
  const double Lx = r.g.lx(), Lz = r.g.lz(), W = r.o.width, H = r.o.height;
  const V3 tgt = cam.target ? *cam.target : V3{Lx / 2, 0.45, Lz / 2};
  const V3 eye{tgt[0] + cam.dist * std::cos(cam.el) * std::sin(cam.az), tgt[1] + cam.dist * std::sin(cam.el),
               tgt[2] + cam.dist * std::cos(cam.el) * std::cos(cam.az)};
  const V3 fw = normalized(sub(tgt, eye)), rt = normalized(cross(fw, {0, 1, 0})), up = cross(rt, fw);
  const double pi = 3.141592653589793;
  const double t = std::tan((cam.fov != 0 ? cam.fov : 30.0) * pi / 360);
  const V3 light = normalized({-0.45, 1.0, 0.65});
  const double sigma = cam.sigma, power = cam.power;
  auto& f = r.f;
  f.fill(0.0f);
  auto set4 = [&](int at, double a, double b, double c, double d) {
    f[at] = float(a); f[at + 1] = float(b); f[at + 2] = float(c); f[at + 3] = float(d);
  };
  set4(0, eye[0], eye[1], eye[2], Lx);
  set4(4, fw[0], fw[1], fw[2], Lz);
  set4(8, rt[0], rt[1], rt[2], t * W / H);
  set4(12, up[0], up[1], up[2], t);
  set4(16, light[0], light[1], light[2], 1.0 / r.g.ny);
  const bool showArrows = extras.loadArrows;
  const double hx = showArrows ? load.w * Lx / 2 : 0, hz = showArrows ? (load.wz >= 0 ? load.wz * Lz / 2 : hx) : 0;
  if (showArrows) set4(20, load.cx * Lx, load.cy, load.cz * Lz, hx);
  set4(24, W, H, sigma, power);
  const size_t ns = std::min<size_t>(supports.size(), 6);
  auto arrows = [](double hh) { return std::max(3.0, std::min(5.0, std::floor(2 * hh / 0.3 + 0.5) + 1)); };  // per axis
  set4(28, hz, arrows(hz), double(ns), arrows(hx));
  const double pad = 0.006;
  for (size_t k = 0; k < ns; k++) {
    const auto& q = supports[k].rect;
    set4(32 + 4 * int(k), q[0] * Lx - pad, q[1] - pad, q[2] * Lz - pad, 0);
    set4(56 + 4 * int(k), q[3] * Lx + pad, q[4] + pad, q[5] * Lz + pad, 0);
  }
  // Empty-brick thresholds on the brick value m = ceil(255 * max). Half a level of margin covers filter rounding.
  //  primary: the marcher ignores a sample when sigma(phi) * dt <= 1e-4 (dt = 0.3 cells), i.e. phi <= (1e-4 / (0.3 A))^(1/p)
  //  shadow: 400 steps of 1.5 cells through phi <= phiS add at most 0.002 of optical depth
  auto thr = [](double x) { return std::floor(255 * x - 0.5); };
  set4(80, thr(std::pow(1e-4 / (0.3 * sigma), 1 / power)), thr(std::pow(0.002 / (600 * sigma), 1 / power)),
       r.o.brick ? double(r.o.brick) : 1e9, 0);
  // bounding box of the load arrows (cone radius 0.022, height 0.2 above the load point); w = 1: arrows are shown
  if (showArrows) {
    const double ax = std::max(hx, 0.02) + 0.024, az = std::max(hz, 0.02) + 0.024;
    set4(84, load.cx * Lx - ax, load.cy - 0.002, load.cz * Lz - az, 1);
    set4(88, load.cx * Lx + ax, load.cy + 0.202, load.cz * Lz + az, 0);
  }
  set4(92, r.bd[0], r.bd[1], r.bd[2], 0);
  if (r.studio) {
    const StudioOptions& F = r.o.studio;
    const Material& m = F.material;
    const V3 L3 = normalized(F.light);
    set4(16, L3[0], L3[1], L3[2], 1.0 / r.g.ny);
    // the primary ray ignores a sample when its optical depth over one step is <= 1e-4
    f[80] = float(thr(std::pow(1e-4 / (F.step * sigma), 1 / power)));
    const V3 key{F.keyColor[0] * F.key, F.keyColor[1] * F.key, F.keyColor[2] * F.key};
    const V3 &sky = F.sky, &hor = F.horizon, &floor = F.floor;
    set4(96, key[0], key[1], key[2], F.softness);
    set4(100, sky[0], sky[1], sky[2], F.aoRange);
    set4(104, hor[0], hor[1], hor[2], F.groundY);
    set4(108, floor[0], floor[1], floor[2], F.pool);
    set4(112, m.albedo[0], m.albedo[1], m.albedo[2], m.rough);
    set4(116, m.f0[0], m.f0[1], m.f0[2], m.metal);
    set4(120, cam.exposure.value_or(F.exposure), F.vignette, F.contrast, F.saturation);
    set4(124, F.far, F.bias, F.groundAoRange, F.rim);
    set4(132, F.normalLod, 0, 0, 0);
    // radiance of the unshadowed floor: albedo * (key * cos + sky light from above)
    V3 c0;
    for (int i = 0; i < 3; i++) c0[i] = floor[i] * (key[i] * L3[1] + 0.5 * (sky[i] + hor[i]));
    set4(128, c0[0], c0[1], c0[2], F.bounce);
    if (r.occ && (!r.haveOccKey || r.occSigma != sigma || r.occPower != power)) {
      // the pyramid stores exp(-sigma phi^power) products
      r.haveOccKey = true; r.occSigma = sigma; r.occPower = power; r.occDirty = true;
      const float ou[4] = {float(sigma), float(power), 0, 0};
      r.device.GetQueue().WriteBuffer(r.OU, 0, ou, sizeof ou);
    }
  }
  if (extras.clearBox) {
    const auto& cb = *extras.clearBox;
    set4(136, cb.lo[0], cb.lo[1], cb.lo[2], 1);
    set4(140, cb.hi[0], cb.hi[1], cb.hi[2], cb.highlight ? 1 : 0);
  }
  r.device.GetQueue().WriteBuffer(r.U, 0, f.data(), f.size() * sizeof(float));
}

void Renderer::Impl::encodeVolume(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
  const uint32_t nx = g.nx, ny = g.ny, nz = g.nz;
  int src = 0;  // 0 = phi, 1 = B[0], 2 = B[1]
  auto srcBuffer = [&](int s) -> const wgpu::Buffer& { return s == 0 ? phi : B[s - 1]; };
  if (o.smooth > 1) {
    auto bp = computePass(enc, ts, "blur");
    int k = 0;
    for (int pass = 0; pass < o.smooth - 1; pass++) {
      for (int ax = 0; ax < 3; ax++) {
        const int dst = 1 + (k++ % 2);
        auto key = std::make_pair(ax, src);
        auto it = blurBG.find(key);
        if (it == blurBG.end()) it = blurBG.emplace(key, bindGroup(device, blur[ax], {PU, srcBuffer(src), srcBuffer(dst)})).first;
        bp.SetPipeline(blur[ax]);
        bp.SetBindGroup(0, it->second);
        bp.DispatchWorkgroups(std::min(blurGroups, 65535u), ceilDiv(blurGroups, 65535));
        src = dst;
      }
    }
    bp.End();
  }
  auto pit = packBG.find(src);
  if (pit == packBG.end()) pit = packBG.emplace(src, bindGroup(device, pack, {PU, srcBuffer(src), VB})).first;
  {
    auto p = computePass(enc, ts, "pack");
    p.SetPipeline(pack);
    p.SetBindGroup(0, pit->second);
    p.DispatchWorkgroups(packGroups[0], packGroups[1], packGroups[2]);
    p.End();
  }
  {
    auto p = computePass(enc, ts, "grad");
    p.SetPipeline(grad);
    p.SetBindGroup(0, gradBG);
    p.DispatchWorkgroups(ceilDiv(nx, 32), ceilDiv(ny, 8), ceilDiv(nz, 4));
    p.End();
  }
  if (o.brick) {
    auto p = computePass(enc, ts, "bricks");
    p.SetPipeline(bricks);
    p.SetBindGroup(0, bricksBG);
    p.DispatchWorkgroups(ceilDiv(bd[0], 4), ceilDiv(bd[1], 4), ceilDiv(bd[2], 4));
    p.End();
  }
  if (occ) encodeOcc(enc, ts);
}

// Transmittance pyramid of the studio look (from the display volume of the last encodeVolume): level 0 from the cell
// bytes, every further level from the one below. Runs with the volume prep, or alone after sigma/power changed.
void Renderer::Impl::encodeOcc(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) {
  auto p = computePass(enc, ts, "occ");
  p.SetPipeline(occ0);
  p.SetBindGroup(0, occ0BG);
  p.DispatchWorkgroups(occ0Groups[0], occ0Groups[1], occ0Groups[2]);
  p.SetPipeline(occN);
  for (size_t i = 0; i < occNBG.size(); i++) {
    p.SetBindGroup(0, occNBG[i]);
    p.DispatchWorkgroups(occNGroups[i][0], occNGroups[i][1], occNGroups[i][2]);
  }
  if (usesNT) {
    p.SetPipeline(nt);
    for (size_t i = 0; i < ntBG.size(); i++) {
      p.SetBindGroup(0, ntBG[i]);
      p.DispatchWorkgroups(ntGroups[i][0], ntGroups[i][1], ntGroups[i][2]);
    }
  }
  p.End();
  occDirty = false;
}

void Renderer::encodeVolume(const wgpu::CommandEncoder& enc, const PassTimestamps& ts) { d_->encodeVolume(enc, ts); }

void Renderer::encode(const wgpu::CommandEncoder& enc, bool volume, const PassTimestamps& ts) {
  Impl& r = *d_;
  r.prep(enc, volume, ts);
  auto p = r.computePass(enc, ts, "march");
  p.SetPipeline(r.pipe);
  p.SetBindGroup(0, r.bg);
  p.DispatchWorkgroups(ceilDiv(r.o.width, 8), ceilDiv(r.o.height, 8));
  p.End();
}

void Renderer::encodeTo(const wgpu::CommandEncoder& enc, const wgpu::TextureView& view, wgpu::TextureFormat format, bool volume,
                        const PassTimestamps& ts) {
  Impl& r = *d_;
  r.prep(enc, volume, ts);
  const bool blit = r.studio && r.o.present == RendererOptions::Present::Blit;
  auto it = r.rp.find(format);
  if (it == r.rp.end()) {
    const std::string code = blit ? wgsl::source("render/blit.wgsl") : marchCode(r.o, Stage::Fragment);
    const wgpu::ShaderModule module = gpu::shaderModule(r.device, code, blit ? "topopt.render.blit" : "topopt.render.marchFragment");
    wgpu::ColorTargetState target;
    target.format = format;
    wgpu::FragmentState fs;
    fs.module = module;
    fs.entryPoint = "fs";
    fs.targetCount = 1;
    fs.targets = &target;
    wgpu::RenderPipelineDescriptor pd;
    pd.label = "topopt.render.present";
    pd.vertex.module = module;
    pd.vertex.entryPoint = "vs";
    pd.fragment = &fs;
    pd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    Impl::RenderTarget rt;
    rt.pipe = r.device.CreateRenderPipeline(&pd);
    if (blit && !r.itex) {
      wgpu::TextureDescriptor td;
      td.label = "topopt.render.image";
      td.size = {r.o.width, r.o.height, 1};
      td.format = wgpu::TextureFormat::RGBA8Unorm;
      td.usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding;
      r.itex = r.device.CreateTexture(&td);
      r.iview = r.itex.CreateView();
    }
    rt.bg = blit ? bindGroup(r.device, rt.pipe, {r.iview}) : r.marchBGFor(rt.pipe, std::nullopt);
    it = r.rp.emplace(format, std::move(rt)).first;
  }
  if (blit) r.encodeToStorage(enc, r.iview, wgpu::TextureFormat::RGBA8Unorm, false, ts);
  wgpu::RenderPassColorAttachment ca;
  ca.view = view;
  ca.loadOp = wgpu::LoadOp::Clear;
  ca.storeOp = wgpu::StoreOp::Store;
  ca.clearValue = {0, 0, 0, 1};
  wgpu::RenderPassDescriptor rd;
  rd.label = blit ? "blit" : "march";
  rd.colorAttachmentCount = 1;
  rd.colorAttachments = &ca;
  if (ts) rd.timestampWrites = ts(blit ? "blit" : "march");
  auto p = enc.BeginRenderPass(&rd);
  p.SetPipeline(it->second.pipe);
  p.SetBindGroup(0, it->second.bg);
  p.Draw(3);
  p.End();
}

void Renderer::Impl::encodeToStorage(const wgpu::CommandEncoder& enc, const wgpu::TextureView& view, wgpu::TextureFormat format,
                                     bool volume, const PassTimestamps& ts) {
  prep(enc, volume, ts);
  auto it = sp.find(format);
  if (it == sp.end()) {
    StorageTarget t;
    t.pipe = gpu::computePipeline(device, marchCode(o, Stage::Storage, storageFormatName(format)), "topopt.render.marchStorage");
    it = sp.emplace(format, std::move(t)).first;
  }
  // bind groups by view; a host that passes a new view every frame only ever keeps the last few
  auto& bgs = it->second.bgs;
  auto b = std::find_if(bgs.begin(), bgs.end(), [&](const auto& e) { return e.first.Get() == view.Get(); });
  if (b == bgs.end()) {
    if (bgs.size() >= 4) bgs.pop_back();
    bgs.insert(bgs.begin(), {view, marchBG(it->second.pipe, Res(view))});
    b = bgs.begin();
  } else if (b != bgs.begin()) {
    std::rotate(bgs.begin(), b, b + 1);
    b = bgs.begin();
  }
  auto p = computePass(enc, ts, "march");
  p.SetPipeline(it->second.pipe);
  p.SetBindGroup(0, b->second);
  p.DispatchWorkgroups(ceilDiv(o.width, 8), ceilDiv(o.height, 8));
  p.End();
}

void Renderer::encodeToStorage(const wgpu::CommandEncoder& enc, const wgpu::TextureView& view, wgpu::TextureFormat format,
                               bool volume, const PassTimestamps& ts) {
  d_->encodeToStorage(enc, view, format, volume, ts);
}

std::vector<Renderer::ShaderText> Renderer::shaderSources(const RendererOptions& o) {
  const bool st = o.look == RendererOptions::Look::Studio;
  const StudioOptions& F = o.studio;
  std::vector<ShaderText> v;
  v.push_back({"pack", packCode(o.smooth > 0)});
  if (o.smooth > 1) for (int ax = 0; ax < 3; ax++) v.push_back({"blur" + std::to_string(ax), blurCode(ax)});
  v.push_back({"grad", gradCode(st)});
  if (o.brick) v.push_back({"bricks", wgsl::source("render/bricks.wgsl")});
  if (st && (F.shadows || F.ao > 0 || F.smoothNormals)) {
    v.push_back({"occ0", wgsl::source("render/occ0.wgsl")});
    v.push_back({"occN", wgsl::source("render/occn.wgsl")});
    if (F.smoothNormals) v.push_back({"nt", wgsl::source("render/nt.wgsl")});
  }
  v.push_back({"march.compute", marchCode(o, Stage::Compute)});
  v.push_back({"march.fragment", marchCode(o, Stage::Fragment)});
  v.push_back({"march.rgba8unorm", marchCode(o, Stage::Storage, "rgba8unorm")});
  v.push_back({"march.bgra8unorm", marchCode(o, Stage::Storage, "bgra8unorm")});
  if (st) v.push_back({"blit", wgsl::source("render/blit.wgsl")});
  return v;
}

}  // namespace topopt
