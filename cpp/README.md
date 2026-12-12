# topopt (C++)

Realtime 3D phase-field topology optimization on WebGPU as a C++ library, plus thin frontends: a headless
command-line tool, a recorder, a native window and the web page (the same C++ built with Emscripten). This is the
project's only 3D implementation: the JavaScript one it was ported from is retired (last present in commit 7a7f529).
The 2D demo (`index.html`, `src/`, `demo/main.js`) is separate and still JavaScript.

```
include/topopt/   public API: solver.h (optimizer, prescribed regions), renderer.h (volume ray marcher),
                  spline.h (deck ribbons from a spline), types.h
src/              the library: host code against <webgpu/webgpu_cpp.h>, a small WGSL preprocessor
shaders/          all WGSL (render/, solver/); embedded into the library at build time
apps/headless/    topopt_headless: benchmarks, stills, videos through ffmpeg
                  topopt_record: the footbridge video (scripted drags, overlay, captions, real-time pacing)
apps/glfw/        topopt_window: interactive window (orbit camera, load gizmo, footbridge handles)
apps/web/         the page's module (main.cpp -> topopt_web.js + topopt_web.wasm)
apps/common/      host helpers shared by the frontends (device, readback, timing, PNG, the demo scenes, the
                  footbridge example scene and its 2D overlay)
web/              the web page's static files: page.js and the built module (3d.html in the repository root loads them)
examples/minimal/ how another project uses the library, in one file
tests/            check.sh (fingerprints of solver, renderer and recorder results), page_check.mjs (the web page)
tools/            fetch_deps.sh, build_web.sh, the check tools; migration/: comparisons against the retired JS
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

`examples/minimal/main.cpp` is a complete program.

### Prescribed regions and distributed loads

Parts of the design can be prescribed: solid (phi = 1) or void (phi = 0) inside boxes, capsules, spheres and ribbons
(flat strips between two points, with an optional void headroom above). A ribbon can carry the load: a total downward
force spread evenly over the nodes of its top surface, instead of the load patch.

```cpp
std::vector<topopt::Primitive> prims;
prims.push_back({.kind = topopt::Primitive::Kind::Box, .role = topopt::Primitive::Role::Void,
                 .a = {0.5, 0.0, 0.2}, .b = {1.5, 0.8, 0.8}});               // keep this box empty
const auto samples = topopt::sampleSpline(controlPoints);                     // centripetal Catmull-Rom
for (auto& p : topopt::ribbonPrimitives(samples, {.width = 0.46, .thickness = 1.0 / ny, .loaded = true}))
  prims.push_back(p);                                                         // a deck along the spline
solver.setPrimitives(prims, {.ribbonLoad = true, .totalF = 1});               // before init(), or at any time later
```

`setPrimitives` may be called every frame while something is dragged: the regions are re-evaluated on the GPU at the
start of the next update, and where a region moved away the design it had covered comes back. Thin prescribed plates
under a distributed load need `SolverParams::f16Krylov = false` (f32 work vectors; about 40% more solver memory),
otherwise the state solver stalls. The footbridge scene of the demos (`apps/common/footbridge.h`: four footings, a
deck through five draggable control points, a movable clearance box) is built from exactly this API; nothing about
it is in the library.

### Coarse grids and sparse updates

A few options of `SolverParams` shorten the way to a design without changing its equations. All are off by default in
the library and on in the demos (`apps/common/scenes.h`). The demos also let the design move at a relative energy
error of the state of 1e-2 (`gateEnergy`; the library's default is 1e-3, which the fingerprints of `tests/` use).

- `sparse`: once a design has formed, most of the grid is void, and an update streams over all of it. With `sparse`,
  an update whose state is calm (energy error below `sparseCalm` times the gate's tolerance, gate open) runs the
  fine-level kernels of the state solver, the line search and the design step only on the tiles that touch the
  active set: the 4^3-cell bricks that hold material and `sparseRings` bricks around them. Outside it the
  displacement stays as it is and acts as boundary data. That is why this is used only in calm phases and never
  for long: a dense update follows at least every `sparsePeriod` updates, whenever the gate closes, and whenever
  the part of the energy error outside the active set exceeds `sparseVoidTol` times the gate's tolerance. (Frozen
  void displacement ties the structure to an artificial foundation; while the state is being re-converged after a
  move of the load or the regions, that slows the solve down instead of speeding it up.) The active set is rebuilt
  on the GPU before a series of sparse updates and after every `sparseRebuild`-th of them; nothing is read back. `Stats::activeFraction`,
  `sparseUpdates` and `denseUpdates` report what happened. The equations are those of the dense update.
- `coarseStart = N`: the first N updates after `init()` run on a second solver of half the resolution (an eighth of
  the cells). `phi()` shows that design, each coarse cell as eight cells; then the design and the displacement are
  interpolated to the full grid, the prescribed regions and the load pad are imposed at full resolution, and the
  updates continue there. `Stats::coarse` and `onCoarseGrid()` are true while a coarse grid runs. Needs grid sizes
  divisible by 8 (by 32 in x with regions); the coarse solver takes about an eighth of the memory on top.
  `coarseStart2 = M`: the first M of those run at a quarter of the resolution (the coarse solver's own coarse start).
- `coarseOnMove = N`: large rearrangements of the design are far cheaper on the coarse grid: an update costs a
  sixth and moves an interface twice as far. When `setLoad` / `setPrimitives` is called while the full grid runs,
  the half-resolution grid takes the current design (the mean of 2x2x2 cells; under prescribed material the design
  that it covers) and the displacement at its nodes, follows the moves, and runs until N updates have passed without
  a further move. Then the full grid takes over exactly as after the opening.
- `coarseAdaptTol = T`: how long the coarse grid keeps finding better layouts differs from scene to scene and from
  move to move (at 512x256x256: about 340 updates in the opening of the cantilever, 160 on the footbridge, 60 to 80
  after a small move of a handle, more than 300 after the deck's load is dragged to half height). With
  `coarseAdaptTol` a coarse phase ends when the coarse grid's objective has changed by less than T (relative) over
  20 of its updates, twice in a row and with an open gate at the samples, but not before `coarseAdaptMinStart`
  updates of the opening or `coarseAdaptMinMove` updates after the last move; `coarseStart` and `coarseOnMove` are
  then the longest phases, and a move during the opening turns the rest of it into a phase after a move. The
  objective is read back every 20 coarse updates (asynchronously: the solver takes the result in `update()`, a few
  updates later). A host whose sessions must be reproducible waits for it after every update
  (`Solver::pendingDecision()`, `app::settleDecisions` in the tools). Off in the demos (the page takes `?adapt=T`):
  the coarse grid finds layouts of lower objective, and with `coarseAdaptTol = 5e-4`, `coarseStart = 400`,
  `coarseOnMove = 300` the four sessions take 20 to 30% less GPU time and settle up to 1% lower, but those layouts
  have fewer members than the full grid's (the cantilever ends with three holes instead of five, the deck's two
  arches come out unequal). The same holds for longer fixed coarse phases.
- `takeoverSharpen`, `takeoverScale`: how the full grid starts at a takeover. An interface of the coarse grid is
  twice as wide in fine cells as the fine grid's own; its equilibrium profile is logistic, so the pointwise map
  p -> p^2 / (p^2 + (1 - p)^2) narrows it to the fine width at its place (`takeoverSharpen = 1`). The interpolated
  displacement is right in shape but belongs to a slightly stiffer discretization: `takeoverScale` multiplies it by
  f.v / v.Kv, its energy minimum along itself, which usually leaves the gate open at the first update.
  The coarse grid's prescribed regions are the full grid's, with two adjustments where a thin feature would fall
  between cells: a ribbon is at least one coarse cell thick, and with `coarseVoidStrip = 4` the void kept above a
  ribbon reaches at least four coarse cells beyond its edges. (A thinner strip does not keep material from growing up
  beside the ribbon: at 256x128x128 the footbridge grows an arch beside its deck when the clearance box is pushed
  under it, which the 512 grid, with a strip of three of its own cells, does not.) `voidMovesOnFullGrid` keeps
  moves that change void regions only on the full grid instead.
- `gateOnMove` (demos: 1e-3, with `gateEnergy = 1e-2`): the gate for the eight updates of the half-resolution grid
  that follow a move of the controls. While the controls move, every update starts from a state that the move has
  just disturbed; the coarse grid's state step brings it back under `gateEnergy` within an update or two, and at 1e-2
  (1% of the energy is 10% of the strains) the design steps then answer to what is left of the disturbance as much as
  to the move. Measured on the footbridge at 512x256x256 with the page's loop: single design steps of a spline drag
  change the material volume by 1 to 2%, back and forth, and the struts under the deck flicker (1.5 per mille of the
  video's pixels jump from one frame to the next during the drags, against 0.2 when the design does not move during
  a drag). With `gateOnMove = 1e-3` the design still follows the drag and that share is 0.3 per mille. So that it
  also follows where the controls move with every update (the scripted sessions of `topopt_solver_trace`), an update
  under this gate takes up to four CG steps instead of two until the gate opens (`stctrl` once more per extra step,
  dispatch groups 13 and 14). An update during those scripted drags then costs 7.6 to 8.5 ms instead of 4.1 to 4.4 at
  512x256x256 (the footbridge's session with its three drags 11% more GPU time, the others 1 to 3%), and the designs
  after the moves are as good as before or better (frozen-design score after moves x5.6 against x5.5). The update
  program exists once per gate (the control kernels have the tolerance in their uniforms).
- `coarseShowLinear`: what `phi()` holds while a coarse grid runs. By the library's default every coarse cell appears
  as its eight cells, which is the coarse iterate exactly but looks ribbed on the full display grid. With
  `coarseShowLinear` the coarse design is interpolated trilinearly between the coarse cell centres instead (nothing
  is sharpened). On in the demos and in the recorder (the owner's decision of 2026-12-11: an interpolated coarse
  iterate is an honest display of it); the page takes `?coarseview=blocks` and the recorder `--coarse-view blocks`
  for the blocks.
- `deferShow`: while a coarse grid runs, `phi()` shows its design; by default a pass after every coarse update
  writes it there. With `deferShow` that pass is left to `Solver::encodeShow(encoder)`, which the frontends call once
  per frame before they draw.
- `stateEvery = N`: in quiet phases one CG step per update keeps the state far more accurate than the gate asks
  for (on the cantilever its energy error is a thousandth of the tolerance). A sparse update whose last measured
  error is below `stateSkipTol` (0.05) times the gate's tolerance leaves the state step out and takes the design
  step alone, with the element energies of the unchanged displacement in the new stiffness; at most N - 1 updates in
  a row do so, then a state step measures the error again. The objective's course stays the same to four digits.
- `sparseStay = F`: a sparse update takes one state step, and when that leaves the gate closed the library's default
  is a dense update next (with a second state step if needed) and one more dense update before sparse updates
  resume: three updates of two to three times the cost. With `sparseStay` a sparse update that left the gate closed
  by a factor of at most F is followed by another sparse update, i.e. one more state step on the active tiles (two in
  a row at most, then the dense update comes). On the deck and the footbridge, where the state's error stays near
  the tolerance, this happens every 10 to 20 updates.
- `sparseRebuildRatio = R`: between two rebuilds of the active set the design moves towards the set's edge, where
  the nodes are held. The multigrid correction knows nothing of that edge and overshoots beside it; the search
  direction then is far stiffer than its residual says (p.Kp / r.z of 20 to 200 instead of 2 to 8), r.z
  over-estimates the state's error by that factor and closes the gate, although |r| and the compliance are as
  before. With `sparseRebuildRatio` a sparse state step with p.Kp > R r.z rebuilds the active set at once (also in
  an update without a design step; the direction then starts afresh), and such a reading counts as mild for
  `sparseStay`. Without it this happened 6 times in 388 full-grid updates on the deck (readings of up to 169 times
  the tolerance), each followed by two dense updates.
- `sparseCoarseMasks = n` (demos: 1): the cause of those over-estimates, treated at its root. A sparse state step
  solves on the active nodes with all others held, but its multigrid correction comes from coarse levels that know
  nothing of the held nodes. With `sparseCoarseMasks` the coarse levels 1 .. n hold their nodes outside the active
  set as well in sparse updates (kernel `nodemaskc`; the V-cycle of the dense updates keeps the levels' own masks,
  so the update program has two). With n = 1 the gate closes far less often on the full grid (512x256x256 sessions:
  deck 88 -> 67 closed-gate updates of 448, footbridge 76 -> 27 of 468), so that more updates move the design, and
  corners gets more updates without a state step (232 -> 259). A sparse update costs 0.2 ms more; the sessions' GPU
  time changes by -3% to +1%. n = 3 is worse on the footbridge.
- `sparseBlurMask` (on by default, also in the library): in a sparse update the design step runs on the tiles of the
  active set, so the smoothed gradient is needed there only. The gradient and the first of the six smoothing passes
  still run on the whole grid (they also give the objective's volume and perimeter sums); the other five leave out
  every workgroup that has no active design tile within the distance over which the step depends on that pass (the
  step reads the direction one cell beyond its tiles and every pass reaches 5 cells along its axis: 1 cell for the
  last pass, up to (6, 6, 11) cells for the second; kernel `blurmask` marks the workgroups when the active set is
  rebuilt, and `blur` with `TMASK` reads the marks in updates whose design step runs on the tiles; the marks are a
  bit per part of 16 cells of the workgroup's cells (`blurmask` with `BITS`), and a thread reads and writes only for
  the parts that are needed). The design step gets the same values: the traces of the four demo sessions at
  512x256x256 are identical in every column but the time, and so are the final designs. Per sparse update this saves
  0.6 ms on the cantilever (19% of the tiles active) and about 0.2 ms on the other scenes.
- With `sparseBlurMask` the gradient pass itself is limited in the same way (margins (6, 11, 11) cells). It also
  gives the objective's volume and perimeter sums as one partial sum per workgroup; these have a buffer of their own
  (`PART_GRAD`), and a workgroup that is left out keeps its partial sum. That is right while the design has changed
  only on the tiles of the same active set since the workgroup last ran: word 9 of the tile counts says so (`setu`
  sets it after a design step on the tiles and clears it after one on the whole grid; `tilelist` clears it at every
  rebuild), and the update after a clearing runs every workgroup.
- Level 1 of the sparse state step (with `sparseCoarseMasks` and `sparseBlurMask`): the level holds every node
  outside the active set, so its block-Jacobi sweeps and its residual + restriction write zeros on the tiles
  without active nodes. Each such tile (two tilings, `tL1` and `tL1R`, flags from `tileflag` with `DIRTY`) has a
  state: 1 active; 2 not active, but the level's buffers hold other values there; 0 not active and zeroed. `bjac`
  and `resrest` with `LSKIP` return at once on tiles in state 0. A sparse state step turns 2 into 0 afterwards, a
  dense one 0 into 2 (`tilemark`), and a rebuild gives a tile that is no longer active 2. The first sweep (`jac0`)
  has tiles of its own (`tL1J`) and does the same. The kernels of the levels below level 1 are the same for the
  sparse and the dense V-cycle and are dispatched once.
- The rebuild of the active set makes the five tile lists in two steps: `tileflag` with a thread per tile, then
  `tilelist`, one workgroup that counts and writes the list (0.35 instead of 1.05 ms per rebuild at 512x256x256).
- In the sparse solver the coarse multigrid levels follow the design only when a state step needs them (no option).
  The plain solver pools the stiffness of the levels 2 and up and factorizes the coarsest level after every design
  step (0.35 ms at any grid size). With `stateEvery` an update may take no state step, and the design step after it
  would redo that work; so a design step of the sparse solver only notes that the levels are out of date (`desctrl`,
  word 8 of the tile counts), and the next update that takes a state step brings them up to date before it (`spmode`,
  dispatch group 12). Every state step sees the same levels as before. `setParams` with `sparse = false` does a
  pending update at once.
- `guardedDispatch` (on by default, also in the library): the solver decides on the GPU which kernels of an update
  run (the design passes behind the energy gate, a second state step, the dense or the sparse variants) and how many
  tiles the sparse ones cover: control kernels write a table of dispatch sizes. Dispatching from that table with
  `dispatchWorkgroupsIndirect` costs a WebGPU implementation a validation pass per dispatch; with Dawn (Chrome, and
  the native tools here) that is a buffer, a bind group and about 0.4 ms of CPU time each, and an update of the
  sparse solver has about 190 of them. At 512x256x256 the page spent 50 to 60 ms of wall time per update on 5 to
  16 ms of GPU work, and a GPU that waits lowers its clocks. With `guardedDispatch` such a kernel is dispatched
  directly at its full size with the table entry bound as a uniform block, and workgroups beyond that entry return
  at once (the guard is added to the kernel's text mechanically; `num_workgroups` becomes the entry). The same
  workgroups do the same work, so all fingerprints are unchanged. What a switched-off kernel still costs is the
  launch of its workgroups, about 0.5 ns each: 0.2 ms of GPU time per update at 512x256x256. (The two copies that
  are switched this way use the kernel `copyb`, which moves 256 bytes per thread: a copy of one word per thread over
  the displacement has 426,000 workgroups and cost 0.2 ms switched off.) Every kernel carries the guard, so that
  each has one pipeline; kernels that nothing switches bind an entry larger than any dispatch.
  `guardedDispatch = false` gives the indirect dispatches back.
- The demos run the opening as 200 updates at half the resolution, `coarseOnMove = 40` with `gateOnMove = 1e-3`, both takeover options,
  `coarseVoidStrip = 4`, `stateEvery = 3`, `sparseStay = 4`, `sparseRebuildRatio = 20`, `sparseCoarseMasks = 1`, and
  looser sparse settings than the library's defaults (`sparsePeriod = 16`, `sparseRebuild = 4`, `sparseCalm = 1`,
  `sparseRings = 1`):
  since large moves of the design now happen on the coarse grid, the full grid only refines. `coarseStart2` is off
  in the demos: a quarter-resolution start reaches a given objective sooner and settles about 1% lower, but its
  designs are visibly simpler (fewer members) than those that start at half the resolution.

`tools/solver_trace.cpp` (`topopt_solver_trace`) records a scripted session per update (GPU time, gate, objective)
and is what the numbers below were measured with; `tools/solver_profile.cpp` times every kernel of an update and
reports how much of the grid is active.

### Things to know

- `Solver::init()` and `Solver::requestStats()` submit small command buffers of their own, because they need
  readbacks. Nothing else submits. `setLoad`, `setPrimitives`, `setParams` and `Renderer::setView` write small
  uniform buffers through the queue, which takes effect immediately: call them between submits, not between two
  `encodeStep` calls on one encoder.
- Asynchronous results arrive through WebGPU callbacks. The host keeps WebGPU's event loop going
  (`instance.ProcessEvents()` natively; the browser does it on the web) and calls `solver.update()`.
- One thread: the thread that owns the device.
- Grid sizes are multiples of 4 that halve down to a few cells (2n x n x n with n = 32 ... 256 is what the page
  offers); regions need nx to be a multiple of 16. With the demo settings, including the half grid,
  solver buffers on the cantilever take about 45 MiB at 128x64x64, 331 MiB at 256x128x128 and 2.49 GiB at
  512x256x256. The footbridge uses f32 work vectors and takes 61 MiB, 452 MiB and 3.39 GiB respectively.
  The first fine smoothing sweep uses the next search direction's storage until the direction is formed.
  Further state steps in the same update reuse the previous direction's storage. The design step uses the
  residual buffer first for alternate blur passes and then for the relaxed design. The device needs the adapter's
  `maxBufferSize` / `maxStorageBufferBindingSize` limits for the large grids.
- `nu`, `e0` and `f16Krylov` are fixed when the solver is constructed; the other parameters can change between
  updates (`setParams`).
- Errors in arguments throw `std::invalid_argument` / `std::logic_error`; GPU errors go to the device's error
  callback, which belongs to the host.

### Using it from another CMake project

```cmake
find_package(Dawn CONFIG REQUIRED)                 # or however your project gets WebGPU
set(TOPOPT_WEBGPU_TARGET dawn::webgpu_dawn)
add_subdirectory(third_party/realtime-topopt/cpp)    # or FetchContent with SOURCE_SUBDIR cpp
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
the headers). Then reconfigure and build. Keys: `1 2 3 4` scene (4: the footbridge), `G` grid size, `Space` pause,
`R` restart, `L` look, `Esc` quit; drag to orbit, wheel to zoom, drag the gizmo to move the load; on the footbridge
drag the spline's control points and the clearance box. `--report SECONDS` prints the frame pacing and exits;
`--selftest` runs scripted drags through the mouse handlers and exits with 0 or 1;
`--platform x11|wayland`, `--present fifo|mailbox|immediate`, `--fullscreen`.
Linux (X11 and Wayland) is what has been run; the Win32 surface path is written but untested, macOS needs a
Metal layer and is not written.

**Recorder** (`topopt_record`): the footbridge video. A scripted session (the deck emerges, two control points
are dragged, the clearance box is pushed under the deck, the camera orbits; 950 frames) is rendered with the cursor,
the handles and the load glyph drawn over it, plus a label and captions.

```sh
cpp/build/native/apps/headless/topopt_record --n 256 --size 1920x1080 --timing-runs 2 \
    --out footbridge.mp4 --ffmpeg node_modules/ffmpeg-static/ffmpeg --stills
```

The recorder plays like the page: the solver has the footbridge scene's demo parameters (`apps/common/scenes.h`:
coarse opening, coarse grid on moves, sparse updates), and every recorded frame is one frame of the page's loop: the
controls (if they moved), as many updates as the page's policy allows (`apps/common/schedule.h`, shared with the web
frontend: a budget of 14 ms of GPU time per frame over the measured cost of an update, at least one, measured
separately for the full and the half-resolution grid) and the render at full resolution, timed with GPU timestamp
queries. The first run of the session applies the policy to its own measurements and fixes every frame's number of
updates; the `--timing-runs` runs without readback and the recording run repeat those, and each frame is then shown
for max(1/60 s, its minimum GPU time over the runs). So the video plays at the speed this GPU runs the page (at the
video's resolution: the page itself renders at most one megapixel), without cuts. The times mean that only while
the GPU is as busy as under the page: a tool that waits for every frame lets it clock down, so pin the clocks while
recording (`sudo nvidia-smi -lgc 2610,3120`, `-lmc 10501,10501`; `-rgc`, `-rmc` afterwards). `--k K` takes a fixed
number of updates per frame instead (the page's `?k=`), `--budget MS` another budget (`?budget=`); `--sparse`,
`--coarse-start`, `--coarse-on-move`, `--gate` and `--coarse-view` are the page's solver options.
Output: `<out>` (H.264, 60 frames/s), `<out>.perupdate.mkv` (one video frame per frame of the loop), `<out>.json`
(timings, updates per frame, objective), `<out>.ass` (captions). `--frame-hashes FILE` writes a fingerprint per
composited frame instead of encoding (no ffmpeg needed; it needs `--k`, since the policy depends on timings).

**Web page**: `3d.html` in the repository root loads `cpp/web/page.js`, which imports `cpp/web/topopt_web.js`
(+ `topopt_web.wasm`), the Emscripten build of `apps/web/main.cpp` and the library. `page.js` keeps the DOM side
(controls, status, the gizmo and footbridge handles drawn on a 2D overlay); device, solver, renderer and the frame
scheduler are C++. URL parameters: `?n=`, `?scene=base|corners|deck|footbridge`, `?k=`, `?budget=`, `?maxpix=`,
`?look=classic`, `?readback=1`, `?orbit=1`.

```sh
cpp/tools/fetch_deps.sh emscripten
cpp/tools/build_web.sh             # builds in cpp/build/web, puts topopt_web.js and topopt_web.wasm into cpp/web/
cpp/tools/build_web.sh --check     # fails if the two files in cpp/web/ are not what the sources produce
python3 -m http.server 8080 --bind 127.0.0.1     # then open http://127.0.0.1:8080/3d.html
```

The two built files (60 KB and 650 KB) are committed: the page is served by GitHub Pages straight from the
repository, without a build step. **After changing C++ or WGSL, rerun `build_web.sh` and commit the result**,
otherwise the page keeps running the old code. The build is reproducible here (same bytes from the same sources with
the pinned emsdk).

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
`#if / #elif / #else / #endif` over flags (`==`, `!=`, `!`, `&&`, `||`), and `${NAME}` substitution.

- `shaders/render/`: one file per renderer shader, variants through `#if`.
- `shaders/solver/`: one template per kernel family (48 files, e.g. `matres.wgsl` for the operator / residual
  kernels, `bjac.wgsl` for the smoother, `vec.wgsl` for vector operations) plus shared code in `inc/` (the element
  kernel, f16 packing, elasticity constants, the tile lookup of sparse dispatch). A family's variants are selected by flags (`F16_X=1`, `MODE=...`), and
  numbers that depend on the grid or the level (tile depths, scale slots, material constants) are `${...}`
  parameters that `src/solver.cpp` fills in.
- `shaders/solver/variants.txt` lists the flag combinations that were checked (111: the 81 of the port, which were
  compared with the JavaScript solver, and those of the sparse updates and the coarse start).
  `src/solver.cpp` refuses to build a pipeline for a combination that is not listed: when a change needs a new
  one, read the expanded shader (`Solver::shaderSources()`), then add the line.

What is baked into the shaders rather than parameterized: the smoothing kernel of the design direction (5 passes,
weight 0.24) and the solver's structure (smoothing sweeps).

## Tests

```sh
cpp/tools/fetch_deps.sh dawn-ref
cmake -S cpp -B cpp/build/ref -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja \
      -DDawn_DIR=$PWD/cpp/third_party/dawn-v20260911.162847/lib64/cmake/Dawn && cmake --build cpp/build/ref
cpp/tests/check.sh                 # solver sessions and the recorder's frames against stored fingerprints
node cpp/tests/page_check.mjs 64   # the web page in headless Chromium (needs `npm install` for playwright)
cpp/build/native/apps/glfw/topopt_window --scene footbridge --n 64 --selftest    # the window (needs a display)
```

`check.sh` runs the scripted sessions in `tests/cases/` (the four demo scenes at 64x32x32 for up to 300 updates, a
load-pad drag, a spline drag and a clearance-box drag on the footbridge, regions next to a patch load, f16 and f32
work vectors; the same kinds of session with sparse updates and with a coarse-to-fine start; and three `_move`
sessions with the demos' options: the opening at a quarter and half the resolution, a move of the load, the load pad
and the footbridge's regions on the coarse grid, and the hand-back to the full grid; `64x32x32_footbridge_move_gate`
is the footbridge's session with the demos' gates, `gateEnergy` 1e-2 and `gateOnMove` 1e-3; `128x64x64_base_sparse_noblurmask`
is `128x64x64_base_sparse` without `sparseBlurMask` and has the same fingerprints; `128x64x64_base_sparse_switch`
switches the sparse solver off after updates without a state step, `128x64x64_base_sparse_toggle` switches it off
and on with a move of the load in between; their fingerprints come from builds without the savings listed above)
and the recorder's 950
composited frames at 320x180, twice (the page's loop and solver with two updates per frame, `--k 2`; and the plain
solver with one update per frame, `--k 1 --sparse 0 --coarse-start 0 --coarse-on-move 0 --gate 1e-3`, which is what the
recorder did before it played like the page: those fingerprints are unchanged), and compares hashes of the design, the scalar slots, the displacement and the frames
with `tests/golden/`. The sessions without `sparse` and `coarseStart` are the ones that were bit-identical to the
JavaScript solver; they pin the plain update, which the two options leave untouched. The fingerprints are exact, so they only hold on the
Dawn revision they were made with (the `ref` build above; `check.sh <build dir>` to use another directory) and
were made on one GPU (NVIDIA, Vulkan). A different Dawn compiles the same WGSL to slightly different machine code:
results then agree to rounding (1 of 255 levels on about 0.1% of the pixels of the studio look; the objective to
about 1e-6 relative after 300 updates of a converging run). After an intended change of results,
`check.sh --update` rewrites the fingerprints.

`page_check.mjs` loads `3d.html` with `?readback=1`, goes through the scenes (switching between the footbridge and
the others recreates the solver), drags the load gizmo, a spline handle and the clearance box with mouse events, and
fails on console errors or implausible statistics. The window's `--selftest` does the same drags natively: it
calls the handlers behind the mouse callbacks with a scripted cursor (the window system's input delivery itself is
not covered).

## History: the JavaScript implementation

The library is a port of the JavaScript solver, renderer and page that this project started with
(`src/topopt3d_fast.js`, `src/wgsl3d_fast.js`, `src/render3d_fast.js`, `src/footbridge.js`, `demo/main3d.js`; last
present in commit 7a7f529). Before the JavaScript side was deleted, both were compared on the same Dawn revision:
solver fields bit for bit (all four scenes with drags, at 64x32x32, 128x64x64 and 256x128x128), rendered images
pixel for pixel, the recorder's frames, the two web pages in headless Chromium, and the time per update at
512x256x256. The fingerprints in `tests/golden/` are those common results.

`tools/migration/` keeps the scripts of that comparison. They extract the JavaScript from the git history into
`cpp/build/js_7a7f529/` on first use and need the `ref` build and `npm install` (the Node `webgpu` package, playwright):

```sh
node cpp/tools/migration/solver_compare.mjs 32,64        # solver fields bit for bit + WGSL text; 128 works too
node cpp/tools/migration/render_wgsl_compare.mjs         # renderer WGSL text, 74 variants
node cpp/tools/migration/render_compare.mjs [--time]     # renderer pixels and view uniforms, 11 cases, 3 output paths
node cpp/tools/migration/solver_time.mjs 256 base        # GPU ms per update at 512x256x256, C++ vs JS
node cpp/tools/migration/web_compare.mjs 64 60 footbridge  # the two pages: n|default, frames, scene
```

`framehash.mjs` stands in for ffmpeg (`--ffmpeg cpp/tools/migration/framehash.mjs`, `FRAME_HASH_OUT=file`) and
writes a SHA-256 per raw frame; with it the recorder's 950 frames (plain solver, one update per frame: the options
of the `recorder_plain` case above) were compared with those of the JavaScript recorder at 640x360 and 1920x1080. That recorder was a working script outside the repository, so this one
comparison cannot be repeated from the git history.

The scripts are not needed for work on the library and can be deleted once nobody wants to repeat the comparison.
