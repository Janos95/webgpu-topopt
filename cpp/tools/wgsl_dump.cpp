// Writes the expanded WGSL of the shader variants the library uses into a directory, one file per variant, for
// comparison against the JavaScript generators during the migration (scratch/fable/cpp/compare_render_wgsl.mjs) and
// for inspection.
//   topopt_wgsl_dump <outdir> [config]      config: studio (default) | classic | studio-smooth1 | classic-smooth2 | ...
#include "topopt/topopt.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s <outdir> [config]\n", argv[0]); return 2; }
  const std::filesystem::path dir = argv[1];
  const std::string config = argc > 2 ? argv[2] : "studio";
  topopt::RendererOptions o;
  if (config.find("classic") != std::string::npos) o.look = topopt::RendererOptions::Look::Classic;
  if (config.find("smooth1") != std::string::npos) o.smooth = 1;
  if (config.find("smooth2") != std::string::npos) o.smooth = 2;
  if (config.find("nobrick") != std::string::npos) o.brick = 0;
  if (config.find("plain") != std::string::npos) {  // every studio feature off / switched
    auto& F = o.studio;
    F.shadows = false; F.ao = 0; F.ground = false; F.agx = false; F.dither = false; F.preint = false; F.jitter = true;
    F.smoothNormals = false;
  }
  if (config.find("ao6") != std::string::npos) o.studio.ao = 6;
  if (config.find("ao3") != std::string::npos) o.studio.ao = 3;
  if (config.find("ao1") != std::string::npos) o.studio.ao = 1;
  std::filesystem::create_directories(dir);
  try {
    for (const auto& s : topopt::Renderer::shaderSources(o)) {
      std::ofstream f(dir / ("render." + s.name + ".wgsl"), std::ios::binary);
      f << s.code;
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
