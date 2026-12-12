# Realtime topology optimization

![Footbridge: dragging the deck's spline and the clearance box while the structure re-forms](media/footbridge.gif)

Topology optimization you can interact with: move the load, bend the deck or push an obstacle into the way, and the
structure re-forms while you watch. Everything runs on the GPU through WebGPU.

- **3D:** https://janosmeny.com/realtime-topopt/3d.html, a 512×256×256 grid (34M elements, 100M unknowns) at
  about 57 fps on an RTX 4070 Ti SUPER. Smaller grids can be picked on the page.
- **2D:** https://janosmeny.com/realtime-topopt/, a 2048×1024 grid.

## How it works

- **Model:** a phase field: compliance plus material cost plus a Modica–Mortola
  perimeter, with linear elasticity on a regular grid of Q1 elements.
- **One update:** one multigrid-preconditioned CG step for the displacement, then a majorize–minimize design step on
  an upper bound of the compliance that needs no extra solve. It runs entirely on the GPU, with no readbacks.
- **Speed:**
  - A run starts on a half-resolution grid, and the optimizer returns to it while you drag.
  - On the full grid, calm updates touch only the region around the material.
- **Rendering:** the phase field is ray-marched directly as a volume, with no mesh extraction.
  - Each cell's opacity grows with its phase value.
  - Empty bricks are skipped.
  - Soft shadows and ambient occlusion are cone-traced through a mip pyramid of the volume's transmittance.
  - The material is shaded with a GGX model, lit on a floor, and tone-mapped with AgX.

The 3D page describes the details, and [cpp/README.md](cpp/README.md) documents the library.

For a good reference on phase-field compliance optimization, see P. Penzler, M. Rumpf and B. Wirth, *A phase-field
model for compliance shape optimization in nonlinear elasticity*, ESAIM: COCV 18 (2012).

## Layout

| Path | What |
|---|---|
| `cpp/` | The 3D solver: a C++ library with WGSL shaders, plus a native window, a headless tool and a video recorder. |
| `3d.html`, `cpp/web/` | The 3D page: the same C++ built with Emscripten. |
| `index.html`, `src/`, `demo/` | The 2D demo, in JavaScript and WGSL. |
| `bench/`, `test/`, `tools/` | Benchmarks and checks for the 2D code. |

## Build and run (3D, Linux)

```sh
cpp/tools/fetch_deps.sh dawn ninja glfw     # prebuilt Dawn, ninja and a local GLFW into cpp/third_party
cmake -S cpp -B cpp/build/native -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja
cmake --build cpp/build/native
cpp/build/native/apps/glfw/topopt_window --scene footbridge --n 256
```

In the window, `1`–`4` switch scenes, `G` changes the grid size, `Space` pauses and `R` restarts.

To rebuild the web page after changing C++ or WGSL, run `cpp/tools/build_web.sh`. The tests are run by
`cpp/tests/check.sh`. Both are described in [cpp/README.md](cpp/README.md).

To run the pages locally, serve the repository root, for example with `python3 -m http.server`, and open
`localhost:8000/3d.html`.
