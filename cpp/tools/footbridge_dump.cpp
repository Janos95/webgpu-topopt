// Prints the footbridge scene's geometry (primitives, deck centerline, load glyph) for given control points, one
// number per token with 17 significant digits, for the comparison against the retired JavaScript
// implementation (cpp/tools/migration/solver_compare.mjs).
//   topopt_footbridge_dump <Lx> <Lz> <ny> <p1z> <p3z> <p2y> <boxcz>
#include "common/footbridge.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
  if (argc < 8) { std::fprintf(stderr, "usage: %s Lx Lz ny p1z p3z p2y boxcz\n", argv[0]); return 2; }
  const double Lx = std::atof(argv[1]), Lz = std::atof(argv[2]);
  const uint32_t ny = uint32_t(std::atoi(argv[3]));
  app::FootbridgeConfig cfg = app::defaultFootbridgeConfig(Lx, Lz);
  cfg.points[1][2] = std::atof(argv[4]);
  cfg.points[3][2] = std::atof(argv[5]);
  cfg.points[2][1] = std::atof(argv[6]);
  cfg.clearBox.cz = std::atof(argv[7]);
  const auto built = app::buildFootbridgePrimitives(cfg, ny);
  auto v3 = [](const topopt::Vec3& p) { std::printf(" %.17g %.17g %.17g", p[0], p[1], p[2]); };
  for (const auto& p : built.prims) {
    std::printf("prim %u %u", unsigned(p.kind), unsigned(p.role));
    v3(p.a); v3(p.b);
    std::printf(" %.17g %.17g %u %.17g %.17g\n", p.r, p.t, p.flags, p.headroom, p.headroomWidthFrac);
  }
  std::printf("samples");
  for (const auto& p : built.samples) v3(p);
  const app::LoadGlyph g = app::sampleDistributedLoad(cfg.points, cfg.loadGlyph);
  std::printf("\nglyph %.17g %.17g\narrows", g.length, g.arrowLen);
  for (const auto& a : g.arrows) { v3(a.tip); v3(a.tail); std::printf(" %.17g", a.alpha); }
  std::printf("\n");
  return 0;
}
