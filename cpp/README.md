# topopt (C++)

Realtime 3D phase-field topology optimization on WebGPU as a C++ library, plus thin frontends: a headless
command-line tool, a native window and the web page (the same C++ built with Emscripten).

```
include/topopt/   public API: solver.h (optimizer), renderer.h (volume ray marcher), types.h
src/              the library: host code against <webgpu/webgpu_cpp.h>, a small WGSL preprocessor
shaders/          all WGSL (render/, solver/); embedded into the library at build time
apps/headless/    topopt_headless: benchmarks, stills, videos through ffmpeg
apps/glfw/        topopt_window: interactive window (orbit camera, load gizmo)
apps/web/         topopt_web.{js,wasm} + 3d.html + page.js: the web page
apps/common/      host helpers shared by the native frontends (device, readback, timing, PNG, demo scenes)
examples/minimal/ how another project uses the library, in one file
tools/            fetch_deps.sh, and the check tools the comparison scripts drive
third_party/      downloaded dependencies (gitignored)
```

## The library

The library has no window, no file I/O and no event loop. It takes a `wgpu::Device` from the host and records
passes into the host's command encoders:

```cpp
#include <topopt/topopt.h>

topopt::Solver solver(device, {256, 128, 128}, {.gamma = 0.35});
solver.setScene(supports);                      // clamped regions
solver.setLoad(load);                           // load patch; may be called again at any time (dragging)
solver.init();                                  // asynchronous: a few GPU round trips
while (!solver.ready()) { instance.ProcessEvents(); solver.update(); }

topopt::Renderer renderer(device, solver.grid(), solver.phi(), {.width = 1280, .height = 720});

// per frame
solver.update();                                // delivers requested statistics
solver.encodeStep(encoder);                     // one optimizer update (or several)
renderer.setView(camera, load, supports);
renderer.encodeTo(encoder, surfaceView, surfaceFormat);
queue.Submit(...);                              // the host submits
```

`examples/minimal/main.cpp` is a complete program. Things to know:

- `Solver::init()` and `Solver::requestStats()` submit small command buffers of their own, because they need
  readbacks. Nothing else submits. `setLoad`, `setParams` and `Renderer::setView` write small uniform buffers through
  the queue, which takes effect immediately: call them between submits, not between two `encodeStep` calls on one
  encoder.
- Asynchronous results arrive through WebGPU callbacks. The host keeps WebGPU's event loop going
  (`instance.ProcessEvents()` natively; the browser does it on the web) and calls `solver.update()`.
- One thread: the thread that owns the device.
- Grid sizes are multiples of 4 that halve down to a few cells (2n x n x n with n = 32 ... 256 is what the page
  offers). Solver buffers: about 45 MiB at 128x64x64, 340 MiB at 256x128x128, 2.6 GiB at 512x256x256; the device needs
  the adapter's `maxBufferSize` / `maxStorageBufferBindingSize` limits for the large grids.
- Errors in arguments throw `std::invalid_argument` / `std::logic_error`; GPU errors go to the device's error
  callback, which belongs to the host.

### Using it from another CMake project

```cmake
find_package(Dawn CONFIG REQUIRED)                 # or however your project gets WebGPU
set(TOPOPT_WEBGPU_TARGET dawn::webgpu_dawn)
add_subdirectory(third_party/webgpu-topopt/cpp)    # or FetchContent with SOURCE_SUBDIR cpp
target_link_libraries(app PRIVATE topopt::topopt)
```

The library target only needs the WebGPU headers: `<webgpu/webgpu_cpp.h>` as shipped by Dawn and by Emscripten's
emdawnwebgpu port. It does not build or link Dawn. Where the headers come from, in this order:

| option | meaning |
| --- | --- |
| `TOPOPT_WEBGPU_TARGET` | a target of yours that carries the include path (and usually the implementation) |
| `TOPOPT_WEBGPU_INCLUDE_DIR` | a directory that contains `webgpu/webgpu_cpp.h` |
| (Emscripten) `TOPOPT_EMDAWNWEBGPU_PORT` | value of `--use-port`; default: the port built into Emscripten |
| an existing `dawn::webgpu_dawn` / `webgpu_dawn` target | Dawn added by the parent project |
| `find_package(Dawn)` | e.g. `-DDawn_DIR=<prefix>/lib64/cmake/Dawn`, or the prebuilt package in `third_party/dawn` |

`TOPOPT_BUILD_APPS` and `TOPOPT_BUILD_TOOLS` (on only when this is the top-level project) build the frontends and
check tools; only those link a WebGPU implementation. C++20 is required (by `webgpu_cpp.h`).

`webgpu_cpp.h` is not a stable API: the library is tested against the Dawn release pinned in `tools/fetch_deps.sh`
(v20261209) and against v20260911. One emdawnwebgpu limitation to know about when you pass a `PassTimestamps`
hook on the web: its glue forwards an unset begin/end query index as 4294967295, which browsers reject, so set
both indices there.

## Building the frontends

```sh
cpp/tools/fetch_deps.sh            # prebuilt Dawn + ninja into cpp/third_party (checksums verified)
cmake -S cpp -B cpp/build/native -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja
cmake --build cpp/build/native

cpp/build/native/apps/headless/topopt_headless --scene deck --n 128 --updates 300 --bench --png deck.png
cpp/build/native/apps/headless/topopt_headless --scene deck --n 256 --updates 1000 --drag 450:462:0.5 \
    --video morph.mp4 --realtime --timing-runs 2 --ffmpeg node_modules/ffmpeg-static/ffmpeg
```

`fetch_deps.sh` takes component names: `dawn` (default), `ninja` (default), `dawn-ref`, `emscripten`, `glfw`, `all`.
It pins versions and SHA-256 checksums; everything lands in `cpp/third_party/`, which is gitignored.

**Window** (`topopt_window`): needs GLFW 3.3+. With root, install `libglfw3-dev`; without, `tools/fetch_deps.sh glfw`
builds GLFW 3.4 locally (it unpacks the distribution's X11/Wayland `-dev` packages into `third_party/sysroot` for
the headers). Then reconfigure and build. Keys: `1 2 3` scene, `G` grid size, `Space` pause, `R` restart, `L` look,
`Esc` quit; drag to orbit, wheel to zoom, drag the gizmo to move the load. `--report SECONDS` prints the frame
pacing and exits; `--platform x11|wayland`, `--present fifo|mailbox|immediate`, `--fullscreen`.
Linux (X11 and Wayland) is what has been run; the Win32 surface path is written but untested, macOS needs a
Metal layer and is not written.

**Web page**:

```sh
cpp/tools/fetch_deps.sh emscripten
source cpp/third_party/emsdk/emsdk_env.sh
emcmake cmake -S cpp -B cpp/build/web -G Ninja -DCMAKE_BUILD_TYPE=Release -DTOPOPT_BUILD_TOOLS=OFF \
    -DTOPOPT_EMDAWNWEBGPU_PORT=$PWD/cpp/third_party/emdawnwebgpu/emdawnwebgpu_pkg/emdawnwebgpu.port.py
cmake --build cpp/build/web        # cpp/build/web/site/: 3d.html, page.js, topopt_web.js, topopt_web.wasm
```

`cpp/build/web/site/` is the complete page (serve it over http). `page.js` keeps the DOM side (controls, status,
the gizmo overlay); device, solver, renderer and the frame scheduler are C++ (`apps/web/main.cpp`). URL parameters as
before: `?n=`, `?scene=`, `?k=`, `?budget=`, `?maxpix=`, `?look=classic`, `?readback=1`, `?orbit=1`.

**No prebuilt Dawn for your platform?** Either point CMake at any Dawn install (`-DDawn_DIR=...`), or build it:

```sh
git clone https://dawn.googlesource.com/dawn && cd dawn && git checkout <revision from fetch_deps.sh>
cmake -S . -B out -G Ninja -DCMAKE_BUILD_TYPE=Release -DDAWN_FETCH_DEPENDENCIES=ON -DDAWN_ENABLE_INSTALL=ON \
      -DDAWN_BUILD_SAMPLES=OFF -DDAWN_BUILD_TESTS=OFF -DTINT_BUILD_TESTS=OFF -DTINT_BUILD_CMD_TOOLS=OFF
cmake --build out && cmake --install out --prefix <prefix>      # then -DDawn_DIR=<prefix>/lib/cmake/Dawn
```

(Building Dawn needs Python 3 and a recent Clang or GCC, and takes a while. This path was not run here; the
prebuilt releases at https://github.com/google/dawn/releases were used.)

## Shaders

All WGSL lives in `shaders/` and is embedded by `cmake/embed_wgsl.cmake`. `src/wgsl.cpp` is a small preprocessor
that specializes the files at run time: `#include "dir/file.wgsl"` (optionally with one `NAME=text` argument),
`#if / #elif / #else / #endif` over defined names, and `${NAME}` substitution.

- `shaders/render/` was written by hand from `src/render3d_fast.js`: one file per shader, variants through `#if`.
- `shaders/solver/` holds one file per kernel variant of the solver's (single) configuration, 51 in all. They were
  produced from the JavaScript generators in `src/wgsl3d_fast.js` by `scratch/fable/cpp/solver_templates.mjs`, which
  ran the JS solver over a sweep of grids, scenes and parameters, grouped the emitted shaders by structure and
  replaced every number that varies (tile depths, per-level scales, elasticity constants) by a named parameter
  that `src/solver.cpp` fills in. The files are plain WGSL with `${...}` placeholders and are meant to be edited
  directly from now on; they still repeat shared code (the element kernel, the f16 helpers), which can be factored
  into `#include`s. What is baked in rather than parameterized: the smoothing kernel of the design direction
  (5 passes, weight 0.24) and the solver's structure (smoothing sweeps, which vectors are f16).

## Checks against the JavaScript implementation

While both implementations exist, these scripts (in `scratch/fable/cpp/`, run with Node from the repository root)
compare them. They need the `ref` build, which uses the Dawn revision of the Node `webgpu` package:

```sh
cpp/tools/fetch_deps.sh dawn-ref
cmake -S cpp -B cpp/build/ref -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja \
      -DDawn_DIR=$PWD/cpp/third_party/dawn-v20260911.162847/lib64/cmake/Dawn && cmake --build cpp/build/ref
export TOPOPT_BUILD=$PWD/cpp/build/ref/
node scratch/fable/cpp/render_wgsl_compare.mjs      # renderer WGSL text, 8 configurations
node scratch/fable/cpp/render_compare.mjs [--time]  # renderer pixels and view uniforms, 8 cases, 3 output paths
node scratch/fable/cpp/solver_compare.mjs 32,64     # solver fields bit for bit + WGSL text (n = 128, 256 work too)
node scratch/fable/cpp/solver_time.mjs 256 base     # GPU ms per update, C++ vs JS
node scratch/fable/cpp/solver_templates.mjs --check # the solver templates still match the JS generators
node scratch/fable/cpp/web_compare.mjs 64 100 base  # the two web pages in headless Chromium
```

Bit-for-bit agreement holds when both sides run on the same Dawn revision. A different Dawn compiles the same WGSL
to slightly different machine code: results then agree to rounding (1 of 255 levels on about 0.1% of the pixels of
the studio look; the objective to about 1e-6 relative after 300 updates of a converging run).
