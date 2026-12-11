// The demo scenes (as on the web page), shared by the frontends. Normalized coordinates, y up.
#pragma once

#include "topopt/topopt.h"

#include <string>
#include <vector>

namespace app {

struct Scene {
  std::string key, name;
  std::vector<topopt::Support> supports;
  topopt::Load load;
  double gamma;        // perimeter weight tuned for the scene
  int loadPad;         // cells of solid pad under the load (0: none)
  double camEl, camDist;
};

inline std::vector<topopt::Support> corners4(std::array<double, 6> (*f)(bool, bool)) {
  std::vector<topopt::Support> v;
  for (int k = 0; k < 4; k++) v.push_back({f(k >> 1, k & 1)});
  return v;
}

inline const std::vector<Scene>& scenes() {
  static const std::vector<Scene> all = {
      {"base", "Cantilever", {{{0, 0, 0, 0, 1, 1}}}, {0.92, 0.5, 0.5, 0.06, -1, 1}, 0.35, 0, 0.36, 3.1},
      {"corners", "Four corner supports",
       corners4([](bool a, bool b) { return std::array<double, 6>{0, a ? 0.82 : 0, b ? 0.82 : 0, 0, a ? 1 : 0.18, b ? 1 : 0.18}; }),
       {0.92, 0.5, 0.5, 0.06, -1, 1}, 0.18, 0, 0.36, 3.1},
      {"deck", "Bridge deck",
       corners4([](bool a, bool b) { return std::array<double, 6>{a ? 0.95 : 0, 0, b ? 0.9 : 0, a ? 1 : 0.05, 0, b ? 1 : 0.1}; }),
       {0.5, 1, 0.5, 0.96, 0.96, 1}, 0.14, 2, 0.30, 3.8},
  };
  return all;
}

inline const Scene* findScene(const std::string& key) {
  for (const Scene& s : scenes()) if (s.key == key) return &s;
  return nullptr;
}

}  // namespace app
