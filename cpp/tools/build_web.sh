#!/usr/bin/env bash
# Builds the web page's module (cpp/apps/web/main.cpp + the library) with Emscripten and puts topopt_web.js and
# topopt_web.wasm into cpp/web/, next to page.js. The page is static: 3d.html (repository root) -> cpp/web/page.js ->
# cpp/web/topopt_web.js -> topopt_web.wasm. GitHub Pages serves the repository as it is, without a build step, so the
# two built files are committed; rerun this script and commit them whenever the C++ side or the shaders change.
#   cpp/tools/build_web.sh            needs cpp/tools/fetch_deps.sh emscripten (pinned emsdk + emdawnwebgpu)
#   cpp/tools/build_web.sh --check    builds, and fails if the files in cpp/web/ are not what the sources produce
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TP="$ROOT/third_party"
[ -f "$TP/emsdk/emsdk_env.sh" ] || { echo "run cpp/tools/fetch_deps.sh emscripten first" >&2; exit 1; }
# shellcheck disable=SC1091
source "$TP/emsdk/emsdk_env.sh" >/dev/null 2>&1
GEN=(); [ -x "$TP/tools/ninja" ] && GEN=(-G Ninja "-DCMAKE_MAKE_PROGRAM=$TP/tools/ninja")
emcmake cmake -S "$ROOT" -B "$ROOT/build/web" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release -DTOPOPT_BUILD_TOOLS=OFF \
  "-DTOPOPT_EMDAWNWEBGPU_PORT=$TP/emdawnwebgpu/emdawnwebgpu_pkg/emdawnwebgpu.port.py" >/dev/null
cmake --build "$ROOT/build/web"
if [ "${1:-}" = "--check" ]; then
  stale=0
  for f in topopt_web.js topopt_web.wasm; do cmp -s "$ROOT/build/web/web/$f" "$ROOT/web/$f" || { echo "cpp/web/$f is stale"; stale=1; }; done
  [ "$stale" = 0 ] && echo "cpp/web/ is up to date" || exit 1
else
  install -m 644 "$ROOT/build/web/web/topopt_web.js" "$ROOT/build/web/web/topopt_web.wasm" "$ROOT/web/"
  ls -l "$ROOT/web/"
  sha256sum "$ROOT/web/topopt_web.js" "$ROOT/web/topopt_web.wasm"
fi
