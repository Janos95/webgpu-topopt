// Renders a given phi field with a given view through all three output paths and writes the raw pixels, for the
// pixel comparison against the retired JavaScript renderer (cpp/tools/migration/render_compare.mjs writes the inputs
// and compares the outputs).
//   topopt_render_check <case.txt> <phi.f32> <outdir> [--time]
// case.txt (one item per line, numbers as written by JavaScript's String()):
//   grid nx ny nz | size W H | look studio|classic | smooth n | brick n
//   cam az el dist fov sigma power | load cx cy cz w wz F   (wz < 0: not set) | support x0 y0 z0 x1 y1 z1
//   arrows 0|1 | clearbox x0 y0 z0 x1 y1 z1 highlight | target x y z
#include "common/native.h"
#include "topopt/topopt.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: %s <case.txt> <phi.f32> <outdir> [--time]\n", argv[0]); return 2; }
  const std::string out = argv[3];
  const bool timing = argc > 4 && !std::strcmp(argv[4], "--time");
  try {
    topopt::Grid grid;
    topopt::RendererOptions o;
    topopt::Camera cam;
    topopt::Load load;
    std::vector<topopt::Support> supports;
    topopt::ViewExtras extras;
    std::ifstream in(argv[1]);
    if (!in) throw std::runtime_error(std::string("cannot open ") + argv[1]);
    for (std::string line; std::getline(in, line);) {
      std::istringstream s(line);
      std::string key;
      if (!(s >> key)) continue;
      if (key == "grid") s >> grid.nx >> grid.ny >> grid.nz;
      else if (key == "size") s >> o.width >> o.height;
      else if (key == "look") { std::string v; s >> v; o.look = v == "classic" ? topopt::RendererOptions::Look::Classic : topopt::RendererOptions::Look::Studio; }
      else if (key == "smooth") s >> o.smooth;
      else if (key == "brick") s >> o.brick;
      else if (key == "cam") s >> cam.az >> cam.el >> cam.dist >> cam.fov >> cam.sigma >> cam.power;
      else if (key == "target") { std::array<double, 3> t; s >> t[0] >> t[1] >> t[2]; cam.target = t; }
      else if (key == "load") s >> load.cx >> load.cy >> load.cz >> load.w >> load.wz >> load.F;
      else if (key == "support") { topopt::Support sp; for (double& v : sp.rect) s >> v; supports.push_back(sp); }
      else if (key == "arrows") { int v = 1; s >> v; extras.loadArrows = v != 0; }
      else if (key == "clearbox") { topopt::ViewExtras::Box b; int hl = 0; s >> b.lo[0] >> b.lo[1] >> b.lo[2] >> b.hi[0] >> b.hi[1] >> b.hi[2] >> hl; b.highlight = hl != 0; extras.clearBox = b; }
      else throw std::runtime_error("unknown key " + key);
    }
    const std::vector<uint8_t> phiBytes = app::readFile(argv[2]);
    if (phiBytes.size() != grid.cells() * 4) throw std::runtime_error("phi file size does not match the grid");

    app::Gpu gpu = app::createGpu({.verbose = true});
    wgpu::BufferDescriptor bd;
    bd.size = phiBytes.size();
    bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer phi = gpu.device.CreateBuffer(&bd);
    gpu.device.GetQueue().WriteBuffer(phi, 0, phiBytes.data(), phiBytes.size());

    topopt::Renderer R(gpu.device, grid, phi, o);
    R.setView(cam, load, supports, extras);
    app::writeFile(out + "/uniforms.f32", R.viewUniforms().data(), R.viewUniforms().size_bytes());
    const uint32_t W = o.width, H = o.height;

    // 1. storage buffer
    {
      wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
      R.encode(enc);
      wgpu::CommandBuffer cb = enc.Finish();
      gpu.device.GetQueue().Submit(1, &cb);
      const auto px = gpu.read(R.output(), 0, uint64_t(W) * H * 4);
      app::writeFile(out + "/encode.rgba", px.data(), px.size());
      app::writePng(out + "/encode.png", W, H, px.data());
    }
    // 2. color attachment (as the page draws into the canvas), 3. storage texture
    wgpu::TextureDescriptor td;
    td.size = {W, H, 1};
    td.format = wgpu::TextureFormat::RGBA8Unorm;
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::StorageBinding;
    {
      wgpu::Texture target = gpu.device.CreateTexture(&td);
      wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
      R.encodeTo(enc, target.CreateView(), wgpu::TextureFormat::RGBA8Unorm);
      wgpu::CommandBuffer cb = enc.Finish();
      gpu.device.GetQueue().Submit(1, &cb);
      const auto px = gpu.readTexture(target, W, H);
      app::writeFile(out + "/encodeTo.rgba", px.data(), px.size());
    }
    {
      wgpu::Texture target = gpu.device.CreateTexture(&td);
      wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
      R.encodeToStorage(enc, target.CreateView(), wgpu::TextureFormat::RGBA8Unorm);
      wgpu::CommandBuffer cb = enc.Finish();
      gpu.device.GetQueue().Submit(1, &cb);
      const auto px = gpu.readTexture(target, W, H);
      app::writeFile(out + "/encodeToStorage.rgba", px.data(), px.size());
    }
    if (timing) {
      // GPU time of volume prep + march into a color attachment (the page's path), min and median over repeats
      app::GpuTimer timer(gpu, 2);
      wgpu::Texture target = gpu.device.CreateTexture(&td);
      wgpu::TextureView view = target.CreateView();
      std::vector<double> full, marchOnly;
      for (int rep = 0; rep < 40; rep++) {
        wgpu::CommandEncoder enc = gpu.device.CreateCommandEncoder();
        timer.begin(enc, 0);
        R.encodeTo(enc, view, wgpu::TextureFormat::RGBA8Unorm, true);
        timer.end(enc, 0);
        timer.begin(enc, 1);
        R.encodeTo(enc, view, wgpu::TextureFormat::RGBA8Unorm, false);
        timer.end(enc, 1);
        timer.resolve(enc);
        wgpu::CommandBuffer cb = enc.Finish();
        gpu.device.GetQueue().Submit(1, &cb);
        const auto ms = timer.readMs();
        full.push_back(ms[0]);
        marchOnly.push_back(ms[1]);
      }
      std::sort(full.begin(), full.end());
      std::sort(marchOnly.begin(), marchOnly.end());
      std::printf("timing encodeTo %ux%u grid %ux%ux%u: volume+march min %.3f ms median %.3f ms; march only min %.3f ms median %.3f ms\n",
                  W, H, grid.nx, grid.ny, grid.nz, full.front(), full[full.size() / 2], marchOnly.front(), marchOnly[marchOnly.size() / 2]);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
