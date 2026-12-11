# Contest entry: Fable (branch `contest-fable`, from 2beff76)

## Summary

Measured on the local RTX 4070 Ti SUPER at 512x256x256, baseline = 2beff76 with its demo defaults:

| | base | corners | deck | footbridge |
| --- | --- | --- | --- | --- |
| scripted session, GPU s (minimum of 3 rounds) | 6.96 -> 3.01 (x2.32) | 8.61 -> 3.94 (x2.19) | 10.67 -> 5.36 (x1.99) | 17.99 -> 5.89 (x3.05) |
| the same session, wall-clock s | about 24 -> 3.1 | about 25 -> 4.0 | about 26 -> 5.5 | about 38 -> 6.0 |
| ms/update during the scripted drags | 27.5 -> 4.6 | 26.0 -> 4.2 | 27.4 -> 4.5 | 29.8 -> 4.5 |
| settled J (150 more state updates) | 5.6781 -> 5.6507 | 4.7114 -> 4.6970 | 4.4168 -> 4.3178 | 4.5079 -> 4.4993 |
| page, headless Chromium: updates/s on the full grid | | 24 -> 60 to 100 | | 24 -> 60 |
| page: frames/s | | 24 to 27 -> 56 to 60 | | 24 to 31 -> 56 to 62 |

(Wall-clock of the baseline: its whole run of three sessions with start-up and settling took 81 / 83 / 85 / 124 s,
the entry's 18 / 22 / 25 / 28 s; the per-session figures of the baseline are estimates from those, the entry's are
measured by the tool.)

Two things are behind this, and they are independent:

**A. Where the work is done** (the update scheme): large rearrangements of the design run on the half-resolution
grid, the full grid only refines, and it skips work that its state does not need. Same solver, formulation and
per-scene parameters.

**B. How the GPU is driven**: the page and the tools were limited by the CPU, not the GPU. Dawn validates every
`dispatchWorkgroupsIndirect` with a compute pass of its own, for which it creates a buffer and a bind group: about
0.4 ms of CPU time per indirect dispatch on this machine, and an update of the sparse solver issued about 190 of
them. At 512x256x256 that is 34 ms of CPU time per update for 5 to 16 ms of GPU work; the 2beff76 page runs
24 frames/s and 24 updates/s there. The entry dispatches these kernels directly and lets them return early on the
GPU (below). This changes no result (all fingerprints are unchanged) and it applies to any solver on this stack,
Neon's included: it is not specific to my update scheme. `topopt_solver_trace --baseline` runs the 2beff76 update
scheme with the entry's dispatches, to separate A from B (table under "Measurements").

## What it does

### A. Update scheme

1. **The half-resolution grid takes over when the controls move** (`SolverParams::coarseOnMove`, demos: 100).
   On the coarse grid an update costs about a quarter and moves an interface twice as far in the domain. On
   `setLoad` / `setPrimitives` the coarse solver (the one that already runs the opening) takes the current design
   (means of 2x2x2 cells; under prescribed material the design that it covers) and the displacement at its nodes,
   follows the moves, and runs until 100 updates have passed without a further move. Then the full grid takes over
   exactly as after the opening. The display shows the coarse iterate meanwhile, each coarse cell as eight cells (as
   during the opening): every frame is a real iterate.
2. **The opening on the coarse grid is 200 updates** instead of 100.
3. **A better hand-back** (`takeoverSharpen`, `takeoverScale`): the interpolated coarse design gets its interfaces
   narrowed to the full grid's width (the equilibrium profile is logistic, so this is the pointwise map
   p -> p^2 / (p^2 + (1 - p)^2)), and the interpolated displacement is scaled along itself to its energy minimum
   (f.v / v.Kv, one statistics pass).
4. **Looser sparse updates on the full grid** (demos: dense refresh every 16th state step instead of every 8th,
   active set rebuilt after every 4th sparse update, sparse whenever the gate is open): safe now because the full
   grid no longer sees large moves.
5. **No state step where the state is far more accurate than needed** (`stateEvery`, demos: 3). A sparse update
   whose last measured energy error is below a twentieth of the gate's tolerance takes the design step alone (with
   the element energies of the unchanged displacement in the new stiffness); at most two updates in a row do so. On
   base and corners this is 45 to 65% of the full-grid updates, each less than half the work.
6. **Sparse updates continue after a mildly closed gate** (`sparseStay`, demos: 4). A sparse update takes one state
   step; when that left the gate closed, 2beff76 ran a dense update (with a second state step if needed) and one
   more dense update before sparse updates resumed. On the deck and the footbridge, where the state's error stays
   near the tolerance, that happened every 10 to 20 updates. Now a sparse update that left the gate closed by a
   factor of at most 4 is followed by another sparse update, i.e. one more state step on the active tiles (two in a
   row at most, then the dense update comes).
7. **The coarse design is written into the display field once per frame** (`deferShow`, `Solver::encodeShow`)
   instead of after every coarse update. The frontends call `encodeShow` before they draw.

One adjustment of the coarse grid's regions, for equivalence of the designs (`coarseVoidStrip`, demos: 4): on the
coarse grid the void kept above a ribbon reaches at least four coarse cells beyond the ribbon's edges. Without it the
half-resolution grid grows an arch beside and above the footbridge deck when the clearance box is pushed under it (the
plain 2beff76 solver does the same when the whole session runs at 256x128x128).

### B. Dispatch (`SolverParams::guardedDispatch`, on by default in the library)

The solver decides on the GPU which kernels of an update run (design passes behind the energy gate, a second state
step, dense or sparse variants) and how many tiles the sparse ones cover: control kernels write a table of dispatch
sizes. Until now the kernels were dispatched from that table with `dispatchWorkgroupsIndirect`. Now each such kernel
is dispatched directly at its full size, with its table entry bound as a uniform block, and starts with
`if (any(workgroup_id >= entry)) { return; }`; `num_workgroups` is limited by the entry. The same workgroups do the
same work. The guard is added to the kernel text mechanically in `Solver::Impl::guardSource`; every kernel carries it
(one pipeline per kernel, start-up time unchanged), and kernels that nothing switches bind an entry larger than any
dispatch. What a switched-off kernel still costs is the launch of its workgroups (about 0.5 ns each; an estimated
0.2 ms of GPU time per update at 512x256x256). The two full-size copies that are switched this way got a kernel with
1/64 of the workgroups (`copyb`).

A second effect of the CPU limit: a GPU that is busy less than about 30% of the time lowers its clocks (nvidia-smi:
P3 instead of P0, memory clock 5001 instead of 10501 MHz), and every kernel then takes about 1.6 times as long by
timestamp queries. My entry's cheap updates were measured that way until today (its earlier figures in this file
were up to 1.6 times too high). `topopt_solver_trace` now keeps the GPU busy and prints the session's wall time next
to the GPU time; they agree within 3%.

## Build and run

```
cpp/tools/fetch_deps.sh all                      # once (Dawn, Dawn v20260911 for the fingerprints, ninja, emsdk)
cmake -S cpp -B cpp/build/ref -G Ninja -DCMAKE_MAKE_PROGRAM=$PWD/cpp/third_party/tools/ninja \
      -DDawn_DIR=$PWD/cpp/third_party/dawn-v20260911.162847/lib64/cmake/Dawn && cmake --build cpp/build/ref
cpp/tests/check.sh                               # 20 scripted sessions + recorder: all fingerprints match
cpp/tools/build_web.sh --check                   # cpp/web/ is up to date
node cpp/tests/page_check.mjs 128                # page check passed

# the scoring runs (demo defaults of the entry): NO --sparse / --coarse-start flags
cpp/build/ref/apps/topopt_solver_trace --scene base       --n 256 --runs 3 --settle 150 --out base.tsv
cpp/build/ref/apps/topopt_solver_trace --scene corners    --n 256 --runs 3 --settle 150 --out corners.tsv
cpp/build/ref/apps/topopt_solver_trace --scene deck       --n 256 --runs 3 --settle 150 --out deck.tsv
cpp/build/ref/apps/topopt_solver_trace --scene footbridge --n 256 --runs 3 --settle 150 --out footbridge.tsv
```

**`topopt_solver_trace` changed in ways that matter for scoring.**
- Without `--sparse` / `--coarse-start` it runs the **demo defaults** (in 2beff76 it ran the plain solver unless
  those flags were given). Passing `--sparse 1 --coarse-start 100` to the entry would force a 100-update opening.
- `--baseline`: the 2beff76 update scheme (sparse, 100 coarse updates at the start, library defaults otherwise) in
  this binary, with guarded dispatches. Its J values equal those of the 2beff76 binary digit for digit.
  `--baseline --set guardedDispatch=0` adds the indirect dispatches back.
- Every step is read back through a mapped buffer of its own that is filled in the step's command buffer; the tool
  blocks only when 2 x `--window` steps are in flight. (Before, each readback submitted a copy and waited for it,
  which drained the queue.) The summary prints the wall time of the session.
- New columns at the end of the tsv: `step`, `scale`, `coarse` (1: the update ran on the coarse grid; J, C, vol,
  per, volFrac, gate, closed are then that grid's), `skip` (1: the update had no state step). New options:
  `--set name=value`, `--freeze-at U`, `--baseline`.

## Measurements

All on the local RTX 4070 Ti SUPER (NVIDIA 595.71), Dawn v20260911 (`cpp/build/ref`), 512x256x256, minima over three
rounds, entry = 8c21578. Baseline = 2beff76 binary with `--sparse 1 --coarse-start 100`. Tables from
`scratch/fable/contest/report.py fin/base fin/entry` (the tsv files and logs are in `scratch/fable/contest/fin/`).

| | base | corners | deck | footbridge |
| --- | --- | --- | --- | --- |
| session, GPU s: baseline -> entry | 6.96 -> 3.01 (x2.32) | 8.61 -> 3.94 (x2.19) | 10.67 -> 5.36 (x1.99) | 17.99 -> 5.89 (x3.05) |
| 2beff76 scheme with the entry's dispatches (`--baseline`), GPU s | 6.71 | 8.34 | 10.46 | 17.60 |
| entry: wall time of the session, s | 3.08 | 4.03 | 5.47 | 6.03 |
| settled J (150 more state updates) | 5.6781 -> 5.6507 | 4.7114 -> 4.6970 | 4.4168 -> 4.3178 | 4.5079 -> 4.4993 |
| updates with a closed gate | 15 -> 28 | 36 -> 64 | 114 -> 148 | 180 -> 214 |
| entry: updates on the coarse grid / without a state step | 312 / 251 of 700 | 312 / 177 of 700 | 312 / 22 of 700 | 638 / 4 of 950 |
| GPU s of the scripted drag(s) | 0.36 -> 0.06 | 0.34 -> 0.05 | 0.36 -> 0.06 | 1.64 -> 0.25; 1.67 -> 0.24; 1.61 -> 0.25 |
| ms/update during the drag(s) | 27.5 -> 4.6 | 26.0 -> 4.2 | 27.4 -> 4.5 | 29.8 -> 4.5; 30.3 -> 4.3; 29.3 -> 4.6 |
| ms/update in quiet phases (mean) | 10.39 -> 5.39 | 12.16 -> 7.22 | 12.79 -> 10.40 | 13.89 -> 11.30 |

The second row says how the factor splits: the 2beff76 binary measures its own scheme 2 to 4% slower than the same
scheme costs on a busy GPU, so in GPU time nearly all of the factor is the update scheme (A). In wall-clock time the
dispatches (B) are the larger part: the 2beff76 scheme with indirect dispatches took 33.3 s for the corners session
in the entry's tool (one round), with guarded dispatches 8.5 s, the entry 4.0 s.

Where the entry's GPU time goes (kind of update: count x median ms):

| | base | corners | deck | footbridge |
| --- | --- | --- | --- | --- |
| coarse grid | 284 x 2.6 | 248 x 2.6 | 209 x 2.6 | 466 x 2.8 |
| coarse grid, closed gate (two state steps) | 28 x 4.7 | 64 x 4.4 | 103 x 4.4 | 172 x 5.0 |
| full grid, sparse with state step | 127 x 7.6 | 197 x 9.7 | 279 x 10.5 | 235 x 10.8 |
| full grid, sparse without state step | 251 x 3.5 | 177 x 4.1 | 22 x 4.4 | 4 x 4.3 |
| full grid, sparse, gate closed | 0 | 0 | 45 x 7.9 | 42 x 8.2 |
| full grid, dense | 10 x 19.0 | 14 x 19.1 | 42 x 19.0 | 31 x 20.6 |

J at equal accumulated GPU time, baseline / entry (c: the value is the coarse grid's; -: the next move has begun):

| | 0.25 s | 0.5 s | 1.0 s | 2.0 s | 3.0 s |
| --- | --- | --- | --- | --- | --- |
| base, opening | 5.846 / 5.799c | 5.742 / 5.664c | 5.708 / 5.625 | 5.674 / - | 5.651 / - |
| base, after the load drag | 5.753 / 5.687c | 5.742 / 5.662 | 5.725 / 5.656 | 5.702 / - | 5.685 / - |
| corners, opening | 4.878 / 4.831c | 4.884 / 4.714c | 4.731 / 4.673 | 4.702 / - | 4.692 / - |
| corners, after the load drag | 6.974 / 4.729c | 4.923 / 4.700 | 4.762 / 4.696 | 4.748 / 4.689 | 4.725 / - |
| deck, opening | 4.259 / 4.240c | 4.381 / 4.230c | 4.323 / 4.309 | 4.312 / 4.307 | 4.310 / - |
| deck, after the pad drag | 45.6 / 4.511c | 5.037 / 4.488 | -20.0 / 4.454 | 5.631 / 4.393 | 4.578 / 4.318 |
| footbridge, opening | 4.023 / 4.014c | 4.219 / 4.004c | 4.061 / - | 4.056 / - | - / - |
| footbridge, after the S-curve drag | 4.230 / 4.088c | 4.190 / 4.133 | 4.136 / - | 4.141 / - | - / - |
| footbridge, after the box push | 8.111 / 4.490c | -0.612 / 4.526 | 5.643 / 4.500 | 4.619 / 4.496 | 4.571 / 4.492 |

(The baseline's 45.6, -20.0 and -0.612 are J estimates of an unconverged state after a move.)

### The primary metric, and a caveat about it

"GPU time until J <= the baseline's J at update N" depends on what J is at that moment, and J is not monotone:
- The J of an unconverged state is an underestimate (it can be negative for a few updates after a move). The
  2beff76 baseline itself "reaches" most of its own after-move targets within a few updates of the move's end.
- On deck and footbridge the coarse grid's J is lower than the full grid's for the same design (4.23 against 4.31,
  4.00 against 4.06: the coarse deck is one coarse cell thick). Both the baseline and the entry cross the
  baseline's J(200) and J(348) during their coarse opening.

| checkpoint | target J | baseline: time of that update | baseline: first J <= target | entry: first J <= target | entry: J <= target from then on |
| --- | --- | --- | --- | --- | --- |
| base, opening, update 100 | 5.7576 | 0.341 s | 0.341 s | 0.291 s | 0.291 s |
| base, opening, update 200 | 5.6898 | 1.467 s | 1.467 s | 0.414 s | 0.414 s |
| base, opening, update 348 | 5.6506 | 3.025 s | 3.025 s | 0.585 s | 0.585 s |
| base, move ending 362, +60 | 5.7344 | 0.686 s | 0.686 s | 0.028 s | 0.028 s |
| base, move ending 362, +120 | 5.7163 | 1.319 s | 1.319 s | 0.080 s | 0.080 s |
| corners, opening, update 100 | 4.7860 | 0.400 s | 0.385 s | 0.328 s | 0.346 s |
| corners, opening, update 200 | 4.7038 | 1.897 s | 1.897 s | 0.569 s | 0.569 s |
| corners, opening, update 348 | 4.6878 | 3.715 s | 3.685 s | 0.635 s | 0.635 s |
| corners, move ending 362, +60 | 4.7657 | 1.166 s | 0.046 s | 0.009 s | 0.091 s |
| corners, move ending 362, +120 | 4.7500 | 1.899 s | 0.046 s | 0.009 s | 0.133 s |
| deck, opening, update 100 | 4.2364 | 0.423 s | 0.295 s | 0.258 s | never (a coarse-grid value) |
| deck, opening, update 200 | 4.3112 | 2.214 s | 0.201 s | 0.177 s | 1.560 s |
| deck, opening, update 348 | 4.3080 | 4.007 s | 0.209 s | 0.184 s | 1.938 s |
| deck, move ending 362, +60 | 6.7365 | 1.695 s | 0.372 s | 0.055 s | 0.118 s |
| deck, move ending 362, +120 | 4.5484 | 3.090 s | 0.372 s | 0.055 s | 0.749 s |
| footbridge, opening, update 100 | 4.0101 | 0.411 s | 0.411 s | 0.294 s | never (a coarse-grid value) |
| footbridge, opening, update 200 | 4.0555 | 2.094 s | 0.180 s | 0.156 s | 0.888 s |
| footbridge, opening, update 228 | 4.0552 | 2.456 s | 0.180 s | 0.156 s | 0.888 s |
| footbridge, move ending 284, +60 | 4.0862 | 1.334 s | 1.241 s | 0.003 s | (next move at 360) |
| footbridge, move ending 284, +120 | 4.3464 | 3.017 s | 0.035 s | 0.003 s | (next move at 360) |
| footbridge, move ending 414, +60 | 4.1279 | 1.293 s | 1.274 s | 0.003 s | (next move at 530) |
| footbridge, move ending 414, +120 | 4.1481 | 2.428 s | 0.844 s | 0.003 s | (next move at 530) |
| footbridge, move ending 584, +60 | 4.6663 | 1.831 s | 0.422 s | 0.010 s | 0.140 s |
| footbridge, move ending 584, +120 | 4.5700 | 3.017 s | 0.422 s | 0.010 s | 0.464 s |

Geometric means of baseline / entry: 26.7 as the scoring is written (baseline's time of the update against the
entry's first crossing, 24 checkpoints); 7.5 with the first crossing for both; 5.2 with "J stays below the target
from then on" for both (18 checkpoints where that happens for the baseline). The small times after the moves are
crossings on the coarse grid during or right after the drag. The weakest honest figure is the deck's opening: the
entry stays below the baseline's J(200) from 1.56 s on, the baseline reaches that update after 2.21 s.

### The page (estimated from headless Chromium; a browser window was not measured)

`scratch/fable/contest/rate.mjs` (playwright, `?readback=1`, 14 s from the first update, 512x256x256):

| | 2beff76 | entry |
| --- | --- | --- |
| corners: frames/s | 24 to 27 | 56 to 60 |
| corners: updates/s, coarse grid / full grid | 38 to 46 / 24 | 95 to 155 / 60 to 100 |
| corners: update number after 14 s | 389 | 1209 |
| footbridge: frames/s | 24 to 31 | 56 to 62 |
| footbridge: updates/s, coarse grid / full grid | 38 to 44 / 24 | 110 to 155 / 60 |
| footbridge: update number after 14 s | 383 | 972 |
| time from navigation to the first update | 2.3 to 2.8 s | 2.8 s |

On a 128x64x64 grid with 16 updates per frame the page reaches about 800 updates/s: 1.2 ms of CPU and launch cost
per update remain (about 200 direct dispatches).

Stills of the end of the four sessions, baseline left, entry right:
`scratch/fable/contest/stills/final/all_pairs.png` (same topologies on base, corners and footbridge; the deck's
arches carry fewer, thicker hangers at a J that is 2.2% lower).

## Checks (8c21578 and the hand-in commit)

- `cpp/tests/check.sh`: all fingerprints match. The 17 fingerprints of 2beff76 are unchanged; three cases are new
  (`64x32x32_{base,deck,footbridge}_move`: coarse opening with a second level, coarse grid on moves, hand-back
  options, `stateEvery`, `coarseVoidStrip`, `sparseStay`).
- `cpp/tools/build_web.sh --check`: up to date. `node cpp/tests/page_check.mjs 128`: passed.
- Page text: 3d.html describes the 200-update coarse opening, the hand-back, the coarse grid on moves (with the
  coarse deck's thickness and the void strip), sparse updates including the stay rule, the dense refresh at every
  sixteenth CG step and the skipped state steps. `cpp/README.md` documents every new option.

## Known issues and limits

- Deck and footbridge opening: the full grid takes over at 0.6 s and needs about 20 updates to work off the
  difference between the coarse and the fine model; its J estimate then oscillates by about 0.005 around the
  plateau (the dense refresh corrects what the sparse updates' frozen void hides), which is why "stays below the
  baseline's J(200)" comes late on the deck.
- While the coarse grid runs, the picture is blocky (2x2x2 cells): for the drag and 100 updates after it (about
  0.3 s of GPU time at 512).
- The footbridge's full-grid updates cost 11 ms, so the page runs one per frame there.
- Memory is unchanged (2.9 GiB, 4.0 GiB on the footbridge); 1024x512x512 does not fit in 16 GB (dense storage).
- The guard relies on WGSL's rule that `workgroup_id` and uniform-buffer values are uniform (an early return before
  `workgroupBarrier()` is then allowed). Checked with Dawn's Tint natively and in Chromium; not on other browsers.
- The page figures are from headless Chromium with the readback path. In a window the compositor shares the GPU.

## What I tried and dropped (measured)

- Quarter-resolution start (`coarseStart2`, kept as an option, off): reaches the baseline's J(348) sooner and
  settles 1% lower, but the designs are visibly simpler (base: 3 holes instead of 5).
- Keeping the CG search direction across design steps: the gate stays closed in 446 to 673 of 700 updates.
- Sparse updates on the coarse grid: base 8% faster, corners, deck and footbridge 1 to 3% slower.
- A larger skip tolerance for the state step (0.1, 0.2 instead of 0.05): within 3% either way.
- K-cycle state step for closed gates (inner CG on multigrid level 1): 1.7x fewer closed-gate updates at 1.4x the
  cost. A stale coarsest-level factorization: more closed-gate updates on the deck (118 -> 141).
- Larger design steps (`scaleMax`, `sdsTau`): no effect on the trajectory; the surrogate limits the step.
- Gradient and smoothing passes on the active tiles only: their reach of 10 cells makes the tile set 70 to 85% of
  the grid (estimated), for a gain of about 5% of a sparse update. Not built.
