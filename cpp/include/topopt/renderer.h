// Volume ray marcher for the design field phi (one f32 per cell, x fastest, then y, then z).
//
// What is shown is the raw field: no thresholding or cleanup. Opacity is sigma * phi^power per cell, so gray phi is
// semi-transparent haze. Two looks: Studio (default: soft key shadow, ambient occlusion, GGX material, floor, AgX
// tone mapping) and Classic (flat shading).
//
// The renderer has no window and submits nothing: it records passes into the host's command encoder.
//   topopt::Renderer r(device, grid, phiBuffer, {.width = 1280, .height = 720});
//   r.setView(camera, load, supports);
//   r.encodeTo(encoder, surfaceView, surfaceFormat);       // or encode() / encodeToStorage()
// Volume preparation (display volume, brick grid, transmittance pyramid) runs inside encode*() while `volume` is
// true; pass false for frames where only the camera changed.
//
// Needs only core WebGPU. phiBuffer must have Storage usage and hold nx * ny * nz f32; nx must be a multiple of 4.
#pragma once

#include "topopt/types.h"

#include <memory>
#include <span>
#include <vector>
#include <string>

namespace topopt {

struct Material {
  std::array<double, 3> albedo{0.46, 0.47, 0.49};
  std::array<double, 3> f0{0.05, 0.05, 0.05};  // specular reflectance at normal incidence
  double rough = 0.33;
  double metal = 0;

  static Material resin() { return {}; }  // satin gray resin / primer (default)
  static Material clay() { return {{0.62, 0.61, 0.59}, {0.04, 0.04, 0.04}, 0.55, 0}; }      // matte light clay
  static Material ceramic() { return {{0.82, 0.81, 0.78}, {0.06, 0.06, 0.06}, 0.2, 0}; }    // glazed white
  static Material aluminium() { return {{0.7, 0.7, 0.7}, {0.86, 0.87, 0.89}, 0.4, 1}; }     // satin aluminium
};

struct StudioOptions {
  bool shadows = true;  // soft shadow of the key light (one cone per pixel)
  int ao = 4;           // cones of the ambient gather: 0 (no occlusion), 1, 3, 4 or 6
  bool ground = true;   // floor with shadow and contact occlusion
  bool agx = true;      // AgX tone mapping; false: clamp + gamma 2.2
  bool dither = true;
  bool preint = true;   // integrate the opacity between samples; false: point samples as in the classic look
  bool jitter = false;  // per-pixel offset of the first sample (only useful with preint = false)
  double step = 0.3;    // ray step in cells
  Material material = Material::resin();
  std::array<double, 3> light{-0.45, 1.0, 0.65};  // direction to the key light
  double key = 1.75;                              // key light: radiance scale,
  std::array<double, 3> keyColor{1.0, 0.97, 0.92};  // tint,
  double softness = 0.07;                           // tan of the light's angular radius
  std::array<double, 3> sky{0.25, 0.27, 0.31};      // ambient light: zenith radiance
  std::array<double, 3> horizon{0.11, 0.12, 0.14};  // and horizon radiance
  double rim = 0.9;                                 // rim light (reflections only)
  // floor: reflectance scale (lit separately from the part, so it may exceed 1), height, radius of the light pool,
  // brightness far away relative to the pool, and how much of its light reaches the part from below
  std::array<double, 3> floor{1.75, 1.75, 1.75};
  double groundY = -0.006, pool = 2.6, far = 0.82, bounce = 0.25;
  // shading normals from 4-cell voxel means where the surface is broad
  bool smoothNormals = true;
  double normalLod = 0, normalLo = 0.15, normalHi = 0.5;
  double aoRange = 0.6, groundAoRange = 0.9, bias = 2.0;  // occlusion ranges (domain heights), cone start offset (cells)
  double exposure = 1.0, vignette = 0.22, contrast = 1.22, saturation = 1.08;  // AgX look
};

struct RendererOptions {
  uint32_t width = 1280, height = 720;
  // Rounds of the [1 2 1]/4 display blur. 0 shows the cells as they are, which is right for the phase-field model's
  // ~3-cell interfaces.
  int smooth = 0;
  uint32_t brick = 8;  // brick edge in cells for empty-space skipping (multiple of 4; 0 = no skipping)
  enum class Look { Studio, Classic } look = Look::Studio;
  StudioOptions studio;
  // How encodeTo draws the studio look. Blit: compute march into an internal texture, then a copy pass (faster).
  // Fragment: march in the fragment shader.
  enum class Present { Blit, Fragment } present = Present::Blit;
};

struct ViewExtras {
  bool loadArrows = true;
  struct Box { std::array<double, 3> lo{}, hi{}; bool highlight = false; };
  std::optional<Box> clearBox;  // domain units
};

class Renderer {
 public:
  Renderer(const wgpu::Device& device, Grid grid, const wgpu::Buffer& phi, const RendererOptions& options = {});
  ~Renderer();
  Renderer(Renderer&&) noexcept;
  Renderer& operator=(Renderer&&) noexcept;

  uint32_t width() const;
  uint32_t height() const;
  const RendererOptions& options() const;

  // Camera, load arrows and supports (up to 6 are drawn) for the following encode*() calls. Writes one uniform
  // buffer through the queue. extras: no load arrows (a ribbon load has no patch to point at), a clearance box
  // drawn as an orange wireframe (studio look).
  void setView(const Camera& camera, const Load& load, std::span<const Support> supports, const ViewExtras& extras = {});

  // Volume prep alone: phi -> display volume, brick grid, transmittance pyramid. Needed once per change of phi.
  void encodeVolume(const wgpu::CommandEncoder& encoder, const PassTimestamps& ts = nullptr);

  // Renders into output(): width * height RGBA8 pixels, row 0 at the top, display-encoded.
  void encode(const wgpu::CommandEncoder& encoder, bool volume = true, const PassTimestamps& ts = nullptr);
  // Storage | CopySrc buffer of width * height u32 (bytes R, G, B, A)
  const wgpu::Buffer& output() const;

  // Draws the same image into a color attachment of size width x height, e.g. the surface texture. The shader
  // writes display-encoded values, so use a non-sRGB format (RGBA8Unorm / BGRA8Unorm).
  void encodeTo(const wgpu::CommandEncoder& encoder, const wgpu::TextureView& view, wgpu::TextureFormat format,
                bool volume = true, const PassTimestamps& ts = nullptr);

  // The compute march writes straight into a storage texture view (RGBA8Unorm, or BGRA8Unorm with the
  // bgra8unorm-storage feature).
  void encodeToStorage(const wgpu::CommandEncoder& encoder, const wgpu::TextureView& view,
                       wgpu::TextureFormat format = wgpu::TextureFormat::RGBA8Unorm, bool volume = true,
                       const PassTimestamps& ts = nullptr);

  // The 144 floats last written by setView (for tests).
  std::span<const float> viewUniforms() const;

  // Expanded WGSL of the shader variants this configuration uses, by name (for tests and inspection).
  struct ShaderText { std::string name, code; };
  static std::vector<ShaderText> shaderSources(const RendererOptions& options);

 private:
  struct Impl;
  std::unique_ptr<Impl> d_;
};

}  // namespace topopt
