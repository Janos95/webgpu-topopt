# Contest entry: Fable (branch `contest-fable`, from 2beff76)

## Summary

Measured on the local RTX 4070 Ti SUPER at 512x256x256, baseline = 2beff76 with its demo defaults:

| | base | corners | deck | footbridge |
| --- | --- | --- | --- | --- |
| scripted session, GPU s (minimum of 3 rounds) | 7.06 -> 2.36 (x2.99) | 8.65 -> 3.21 (x2.70) | 10.60 -> 5.75 (x1.84) | 17.97 -> 6.34 (x2.83) |
| the same session, wall-clock s | about 24 -> 2.4 | about 25 -> 3.3 | about 26 -> 5.9 | about 38 -> 6.5 |
| ms/update during the scripted drags | 27.7 -> 4.6 | 26.0 -> 4.3 | 27.3 -> 4.5 | 29.8 -> 4.6 |
| ms/update in quiet phases | 10.4 -> 3.6 | 12.2 -> 5.1 | 12.8 -> 8.7 | 13.9 -> 8.8 |
| settled J (150 more state updates) | 5.6781 -> 5.6584 | 4.7114 -> 4.6977 | 4.4168 -> 4.4086 | 4.5079 -> 4.5004 |
| time to the same objective of the design: opening; after a move (see below) | x5; x4 or more (J column) | x5; x4 or more (J column) | x1.5 to 2.8; x1.8 | x1.5; x4.8 |
| page, headless Chromium: updates/s on the full grid | | 24 -> 98 to 147 | | 24 -> 64 to 98 |
| page: frames/s | | 24 to 27 -> 56 to 60 | | 24 to 31 -> 52 to 58 |
| page, during a 2 s drag of the load: frames/s; updates/s | | 18 to 28 -> 54 to 62; 13 to 25 -> 143 to 323 | | |

(Wall-clock of the baseline: its whole run of three sessions with start-up and settling took 81 / 83 / 85 / 124 s;
the per-session figures of the baseline are estimates from those, the entry's are measured by the tool.)

Designs: the same topologies as the baseline on all four scenes, at the end of the opening and at the end of the
sessions (stills under "Measurements"). The geometric mean over the 24 checkpoints of the primary metric as it is
written is 23; read more strictly it is 4.8 to 6.6 (see "The primary metric, and a caveat about it").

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

1. **The half-resolution grid takes over when the controls move** (`SolverParams::coarseOnMove`, demos: 40). On the
   coarse grid an update costs about a quarter and moves an interface twice as far in the domain. On `setLoad` /
   `setPrimitives` the coarse solver (the one that already runs the opening) takes the current design (means of 2x2x2
   cells; under prescribed material the design that it covers) and the displacement at its nodes, follows the moves,
   and runs until 40 updates have passed without a further move. Then the full grid takes over exactly as after the
   opening. The display shows the coarse iterate meanwhile, interpolated linearly to the display grid as during the
   opening (`?coarseview=blocks`: each coarse cell as eight cells): every frame is a real iterate. Why only 40: the
   coarse grid follows the drag and starts the rearrangement, but the full grid decides the layout. Left to the coarse
   grid for longer, the layout becomes the half-resolution problem's, which has fewer members (see "What I tried and
   dropped").
2. **The opening on the coarse grid is 200 updates** instead of 100.
3. **A better hand-back** (`takeoverSharpen`, `takeoverScale`): the interpolated coarse design gets its interfaces
   narrowed to the full grid's width (the equilibrium profile is logistic, so this is the pointwise map
   p -> p^2 / (p^2 + (1 - p)^2)), and the interpolated displacement is scaled along itself to its energy minimum
   (f.v / v.Kv, one statistics pass).
4. **Looser sparse updates on the full grid** (demos: dense refresh every 16th state step instead of every 8th,
   active set rebuilt after every 4th sparse update, sparse whenever the gate is open, and an active set that
   reaches one brick of 4 cells beyond the bricks with material instead of two): safe now because the full grid no
   longer sees large moves. The active tiles are 19 / 29 / 39 / 32% of the grid instead of 22 / 36 / 45 / 38%.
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
7. **The active set is rebuilt when the state step shows that the design has reached its edge**
   (`sparseRebuildRatio`, demos: 20). Between two rebuilds (every 4th sparse update) the design moves towards the
   edge of the active set, where the nodes are held. The multigrid correction knows nothing of that edge and
   overshoots beside it: the search direction is then far stiffer than its residual says (p.Kp / r.z of 20 to 200
   instead of 2 to 8), r.z over-estimates the state's error by that factor and closes the gate, while |r| and the
   compliance are as before. This appeared with point 6 (and rarely after the skipped state steps of point 5): 6
   readings of up to 169 times the tolerance in the deck's 388 full-grid updates, each followed by two dense
   updates. Now a sparse state step with p.Kp > 20 r.z rebuilds the active set at once, and such a reading counts
   as mild for point 6.
8. **In sparse updates the first coarse level holds its nodes outside the active set too** (`sparseCoarseMasks`,
   demos: 1). This treats the cause of point 7 at its root: the sparse state step solves on the active nodes with
   all others held, and now the first coarse level of its multigrid correction solves that problem too (a node of
   level 1 is active when the fine node it lies on is; the V-cycle of the dense updates keeps the levels' own
   masks). The gate then closes far less often after a hand-back (deck 88 -> 67 closed-gate full-grid updates,
   footbridge 76 -> 27), more updates move the design, and the settled J of all four sessions is below the
   baseline's. A sparse update costs 0.2 ms more.
9. **The coarse design is written into the display field once per frame** (`deferShow`, `Solver::encodeShow`)
   instead of after every coarse update. The frontends call `encodeShow` before they draw.
10. **In sparse updates the gradient is smoothed only where the design step needs it** (`sparseBlurMask`, on by
   default in the library; added at 17:00 UTC). The design step of a sparse update runs on the tiles of the active
   set, but the gradient and its six smoothing passes ran on the whole grid: 1.85 ms of every full-grid update, more
   than half of a base update without a state step. Now the last five passes leave out every workgroup that has no
   active design tile within the distance over which the step depends on that pass (1 to 11 cells; kernel
   `blurmask` marks the workgroups whenever the active set is rebuilt). The gradient and the first pass stayed on the
   whole grid at first (they also give the objective's sums; point 13 limits them too). The design step gets the same values: the traces of the four
   sessions at 512x256x256 are identical to those without the option in every column but the time, and the final
   designs are byte-identical. It saves 0.6 ms per sparse update on base (19% of the tiles active) and 0.2 to
   0.3 ms on the other scenes, whose structures leave few workgroups without an active tile nearby. Since 18:45 UTC
   the same holds inside a workgroup: its cells are cut into parts of 16 cells, each with a bit that says whether an
   active tile is within reach, and a thread reads and writes only for needed parts (another 0.1 ms per update).
11. **The coarse multigrid levels follow the design only when a state step needs them** (sparse solver; added at
   17:20 UTC). After every design step the stiffness of the levels 2 and up was pooled and the coarsest level
   factorized anew (0.35 ms, of which the factorization is 0.3). An update without a state step (point 5) does not
   use them, and the design step after it redoes them. Now a design step only notes that they are out of date
   (`desctrl`), and the next update that takes a state step brings them up to date first (`spmode`, group 12). Every
   state step sees the same values, so again no result changes (same check as for point 10). An update without a
   state step costs 0.3 ms less (base: 2.7 -> 2.4 ms). When the sparse solver is switched off, the pending update is
   done at once (`128x64x64_base_sparse_switch`: its fingerprints were made with the commit before this point).

12. **A faster rebuild of the active set** (added at 17:55 UTC). The rebuild after every fourth sparse update cost
   1.05 ms, of which 0.84 ms were the five tile lists: one workgroup each, in which every thread tested a run of
   about 40 tiles against the bricks one after the other. Now a kernel with a thread per tile sets the flags
   (`tileflag`) and the one-workgroup kernel only counts and lists them (`tilelist`). The same lists; traces and
   designs unchanged; the rebuild costs 0.35 ms.

13. **The gradient pass is limited like the smoothing passes of point 10** (added at 18:00 UTC). It also produces
   the objective's volume and perimeter sums, one partial sum per workgroup. A workgroup without an active design
   tile within reach now keeps its partial sum from the last time it ran (the sums get a buffer of their own), which
   is still right as long as the design has changed only on the tiles of the same active set since. So the update
   after a rebuild of the active set or after a design step on the whole grid runs every workgroup, and the following
   ones leave the far ones out (a flag that the update program keeps on the GPU). The sums, and so the J column, are
   the same to the last digit. On base the pass costs 0.28 instead of 0.54 ms in three of four sparse updates; on
   the other scenes the gain is small (0.40 instead of 0.55 ms on the deck).

14. **Level 1 of the sparse state step leaves out the tiles without active nodes** (added at 18:10 UTC). With
   point 8 the first coarse level holds every node outside the active set, so its smoother and its residual write
   zeros there, on tiles of 30 x 30 x 32 cells of the full grid, in every sparse state step: 1.2 ms on the whole
   level. Now every such tile has a state on the GPU: once a sparse state step has zeroed it, its workgroups return
   at once, until a dense state step has written other values there or the tile has become active and inactive
   again (`tileflag` with `DIRTY`, `tilemark`; `bjac`, `resrest` and, since 18:40 UTC, `jac0` with `LSKIP`). The
   values that the active nodes read are the same zeros; the traces, the designs and the settled J are unchanged. A
   sparse state step costs 0.4 to 0.7 ms less on every scene.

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
1/64 of the workgroups (`copyb`). Counted at the end: an update at 512x256x256 launched 372,000 workgroups of
switched kernels. Two cuts at 17:15 UTC take 180,000 of them and 0.11 ms off every full-grid update (measured): the
node-mask kernel of the active-set rebuild (132,000 workgroups in every update, for a kernel that runs in every
fourth sparse update) now covers 16 rows per thread and has 8,700; and the smoothing passes of point 10 are one
variant that reads the update's mode, instead of a whole-grid and a masked variant that are switched. A third at
18:20 UTC: the V-cycles of the sparse and of the dense state step differ on level 1 only, so the kernels of the levels
below are dispatched once for both (36 dispatches less per update; 0.02 ms).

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
cpp/tests/check.sh                               # 24 scripted sessions + recorder: all fingerprints match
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
  per, volFrac, gate, closed are then that grid's), `skip` (1: the update had no state step), `dpred` (what the
  design step's surrogate promised, relative to J). New options: `--set name=value`, `--freeze-at U`, `--baseline`.

## Measurements

All on the local RTX 4070 Ti SUPER (NVIDIA 595.71), Dawn v20260911 (`cpp/build/ref`), 512x256x256, minima over three
rounds. Entry = the hand-in build; baseline = 2beff76 binary with `--sparse 1 --coarse-start 100`. Tables from
`scratch/fable/contest/report.py fin3/base fin10/entry` (tsv files and logs in `scratch/fable/contest/`; the other
`fin*` folders hold rounds of earlier commits: `fin5/entry` is 0a870ef, the entry without points 10 to 14,
`fin6/entry` b24c631, with point 10, and `fin7/entry` 70d9692, with points 10 and 11; their traces equal the
hand-in's in every column but the time. `fin3/entry` has 100 coarse updates after a move, `fin_om40/entry` 40 and no
point 8; `fin9/entry` is 9cd658d, the hand-in without the parts of 16 cells in point 10 and the first sweep in
point 14). A second run of three rounds of the hand-in build gave 2.359 / 3.204 / 5.744 / 6.337 s.

| | base | corners | deck | footbridge |
| --- | --- | --- | --- | --- |
| session, GPU s: baseline -> entry | 7.06 -> 2.36 (x2.99) | 8.65 -> 3.21 (x2.70) | 10.60 -> 5.75 (x1.84) | 17.97 -> 6.34 (x2.83) |
| 2beff76 scheme with the entry's dispatches (`--baseline`), GPU s | 6.71 | 8.34 | 10.53 | 17.60 |
| entry: wall time of the session, s | 2.42 | 3.28 | 5.88 | 6.50 |
| settled J (150 more state updates) | 5.6781 -> 5.6584 | 4.7114 -> 4.6977 | 4.4168 -> 4.4086 | 4.5079 -> 4.5004 |
| updates with a closed gate | 15 -> 28 | 36 -> 56 | 114 -> 149 | 180 -> 197 |
| entry: updates on the coarse grid / without a state step | 252 / 291 of 700 | 252 / 259 of 700 | 252 / 18 of 700 | 482 / 40 of 950 |
| GPU s of the scripted drag(s) | 0.36 -> 0.06 | 0.34 -> 0.06 | 0.36 -> 0.06 | 1.64 -> 0.25; 1.67 -> 0.24; 1.61 -> 0.25 |
| ms/update during the drag(s) | 27.7 -> 4.6 | 26.0 -> 4.3 | 27.3 -> 4.5 | 29.8 -> 4.6; 30.3 -> 4.4; 29.4 -> 4.5 |
| ms/update in quiet phases (mean) | 10.39 -> 3.58 | 12.15 -> 5.11 | 12.80 -> 8.74 | 13.89 -> 8.81 |

(The baseline's base session measured 6.96, 7.20 and 7.06 s in three rounds of three; the other scenes repeated
within 1%.)

The second row says how the factor splits: the 2beff76 binary measures its own scheme 2 to 7% slower than the same
scheme costs on a busy GPU, so in GPU time nearly all of the factor is the update scheme (A). In wall-clock time the
dispatches (B) are the larger part: the 2beff76 scheme with indirect dispatches took 33.3 s for the corners session
in the entry's tool (one round), with guarded dispatches 8.5 s, the entry 3.3 s.

Where the entry's GPU time goes (kind of update: count x median ms):

| | base | corners | deck | footbridge |
| --- | --- | --- | --- | --- |
| coarse grid | 224 x 2.6 | 196 x 2.6 | 170 x 2.6 | 312 x 2.8 |
| coarse grid, closed gate (two state steps) | 28 x 4.7 | 56 x 4.7 | 82 x 4.4 | 170 x 5.0 |
| full grid, sparse with state step | 146 x 5.4 | 176 x 7.7 | 317 x 8.9 | 366 x 8.8 |
| full grid, sparse without state step | 291 x 2.2 | 259 x 3.1 | 18 x 3.4 | 40 x 3.2 |
| full grid, sparse, gate closed | 0 | 0 | 67 x 9.1 | 27 x 7.7 |
| full grid, dense | 11 x 18.6 | 13 x 18.6 | 46 x 18.6 | 35 x 20.2 |

J at equal accumulated GPU time, baseline / entry (c: the value is the coarse grid's; -: the next move has begun):

| | 0.25 s | 0.5 s | 1.0 s | 2.0 s | 3.0 s |
| --- | --- | --- | --- | --- | --- |
| base, opening | 5.846 / 5.799c | 6.076 / 5.663c | 5.712 / 5.621 | 5.677 / - | 5.653 / - |
| base, after the load drag | 5.753 / 5.684 | 5.742 / 5.675 | 5.725 / 5.662 | 5.701 / - | 5.685 / - |
| corners, opening | 4.878 / 4.831c | 4.884 / 4.714c | 4.735 / 4.673 | 4.704 / - | 4.694 / - |
| corners, after the load drag | 6.974 / 4.716 | 4.923 / 4.712 | 4.762 / 4.702 | 4.748 / - | 4.725 / - |
| deck, opening | 4.259 / 4.240c | 4.530 / 4.230c | 4.319 / 4.309 | 4.311 / - | 4.310 / - |
| deck, after the pad drag | 45.573 / 9.922 | 5.037 / 5.114 | -20.040 / 5.022 | 5.721 / 4.489 | 4.578 / 4.431 |
| footbridge, opening | 4.023 / 4.011c | 4.219 / 4.004c | 4.060 / - | 4.056 / - | - / - |
| footbridge, after the first handle drag | 4.143 / 4.114 | 4.124 / 4.100 | 4.091 / - | - / - | - / - |
| footbridge, after the S-curve drag | 4.230 / 4.167 | 4.190 / 4.139 | 4.136 / - | 4.141 / - | - / - |
| footbridge, after the box push | 8.111 / 4.779 | -0.612 / 4.603 | 5.643 / 4.552 | 4.619 / 4.516 | 4.571 / 4.498 |

(The baseline's 45.573, -20.040 and -0.612 and the entry's 9.922 are J estimates of an unconverged state after a
move.)

### The primary metric, and a caveat about it

"GPU time until J <= the baseline's J at update N" depends on what J is at that moment, and J is not monotone:
- The J of an unconverged state is an underestimate (it can be negative for a few updates after a move). The
  2beff76 baseline itself "reaches" most of its own after-move targets within a few updates of the move's end.
- On deck and footbridge the coarse grid's J is lower than the full grid's for the same design (4.23 against 4.31,
  4.00 against 4.06: the coarse deck is one coarse cell thick). Both the baseline and the entry cross the
  baseline's J(200) and J(348) during their coarse opening.

| checkpoint | target J | baseline: time of that update | baseline: first J <= target | entry: first J <= target | entry: J <= target from then on |
| --- | --- | --- | --- | --- | --- |
| base, opening, update 100 | 5.7576 | 0.364 s | 0.364 s | 0.290 s | 0.290 s |
| base, opening, update 200 | 5.6898 | 1.558 s | 1.558 s | 0.413 s | 0.413 s |
| base, opening, update 348 | 5.6506 | 3.133 s | 3.133 s | 0.582 s | 0.582 s |
| base, move ending 362, +60 | 5.7344 | 0.686 s | 0.686 s | 0.028 s | 0.028 s |
| base, move ending 362, +120 | 5.7163 | 1.312 s | 1.312 s | 0.080 s | 0.080 s |
| corners, opening, update 100 | 4.7860 | 0.431 s | 0.416 s | 0.328 s | 0.346 s |
| corners, opening, update 200 | 4.7038 | 1.938 s | 1.938 s | 0.569 s | 0.569 s |
| corners, opening, update 348 | 4.6878 | 3.755 s | 3.725 s | 0.632 s | 0.632 s |
| corners, move ending 362, +60 | 4.7657 | 1.165 s | 0.046 s | 0.063 s | 0.063 s |
| corners, move ending 362, +120 | 4.7500 | 1.899 s | 0.046 s | 0.092 s | 0.092 s |
| deck, opening, update 100 | 4.2364 | 0.383 s | 0.296 s | 0.258 s | never (a coarse-grid value) |
| deck, opening, update 200 | 4.3112 | 2.145 s | 0.201 s | 0.177 s | 0.879 s |
| deck, opening, update 348 | 4.3080 | 3.938 s | 0.209 s | 0.184 s | 1.568 s |
| deck, move ending 362, +60 | 6.7365 | 1.697 s | 0.374 s | 0.036 s | 0.395 s |
| deck, move ending 362, +120 | 4.5484 | 3.094 s | 0.374 s | 0.036 s | 1.587 s |
| footbridge, opening, update 100 | 4.0101 | 0.397 s | 0.397 s | 0.294 s | never (a coarse-grid value) |
| footbridge, opening, update 200 | 4.0555 | 2.064 s | 0.180 s | 0.156 s | 0.779 s |
| footbridge, opening, update 228 | 4.0552 | 2.425 s | 0.180 s | 0.156 s | 0.779 s |
| footbridge, move ending 284, +60 | 4.0862 | 1.334 s | 1.241 s | 0.003 s | not before the next move |
| footbridge, move ending 284, +120 | 4.3464 | 3.016 s | 0.035 s | 0.003 s | not before the next move |
| footbridge, move ending 414, +60 | 4.1279 | 1.294 s | 1.275 s | 0.003 s | not before the next move |
| footbridge, move ending 414, +120 | 4.1481 | 2.429 s | 0.845 s | 0.003 s | not before the next move |
| footbridge, move ending 584, +60 | 4.6663 | 1.831 s | 0.422 s | 0.010 s | 0.403 s |
| footbridge, move ending 584, +120 | 4.5700 | 3.018 s | 0.422 s | 0.010 s | 0.742 s |

Geometric means of baseline / entry: 23.2 as the scoring is written (baseline's time of the update against the
entry's first crossing, 24 checkpoints); 6.6 with the first crossing for both; 4.8 with "J stays below the target
from then on" for both (the 18 checkpoints where that happens for both). The small times after the moves are
crossings on the coarse grid during or right after the drag.

### The objective of the design itself, at equal GPU time

Because of these effects I also measured what the scoring is after directly: the session is stopped at update U,
the design frozen, and the state converged with 150 state-only updates (`--updates U --settle 150`; baseline scheme
through `--baseline`, which reproduces the 2beff76 binary's trajectory). One round each; GPU time from the tsv files
of the three-round runs. (The entry's GPU times in this table and in the paragraph below it are those of 0a870ef,
the entry without points 10 to 14. The hand-in build has the same designs at the same updates and reaches them
sooner: at the end of the sessions by 23% on base, 13% on corners, 7% on the deck and 8% on the footbridge, less at
the earlier updates.)

| | baseline: J of the design (GPU time) | entry: J of the design (GPU time) |
| --- | --- | --- |
| base, end of the opening (update 348) | 5.6504 (3.13 s) | 5.6189 (1.34 s) |
| corners, end of the opening (348) | 4.6880 (3.75 s) | 4.6693 (1.61 s) |
| deck, opening | 4.3247 (2.15 s, update 200); 4.3187 (2.75 s); 4.3120 (3.36 s); 4.3104 (3.66 s); 4.3093 (3.94 s, update 348) | 4.3368 (0.71 s); 4.3220 (0.89 s); 4.3337 (1.04 s); 4.3171 (1.63 s); 4.3148 (2.11 s, update 348) |
| deck, after the pad drag (time from its end) | 6.7474 (1.66 s, +60 updates); 4.5790 (3.08 s, +120) | 5.5958 (0.40 s); 5.1787 (0.91 s); 4.6468 (1.47 s); 4.5202 (1.95 s); 4.4696 (2.60 s); 4.4338 (3.40 s) |
| footbridge, opening | 4.0876 (0.76 s); 4.0703 (1.13 s); 4.0646 (1.43 s); 4.0629 (1.75 s); 4.0624 (2.06 s, update 200); 4.0612 (2.43 s, update 228) | 4.0955 (0.70 s); 4.0688 (0.80 s); 4.0694 (0.93 s, update 228) |
| footbridge, after the box push (time from its end) | 4.7136 (1.80 s, +60); 4.6019 (3.00 s, +120) | 4.6606 (0.40 s); 4.6032 (0.63 s); 4.5643 (0.96 s); 4.5468 (1.39 s); 4.5270 (2.14 s) |
| base, after the load drag | (J column: 5.7344 at 0.69 s, +60; 5.7163 at 1.31 s, +120) | 5.6909 (0.17 s); 5.6836 (0.32 s); 5.6752 (0.64 s) |
| corners, after the load drag | (J column: 4.7657 at 1.17 s, +60; 4.7500 at 1.90 s, +120) | 4.7265 (0.20 s); 4.7178 (0.42 s); 4.7100 (0.81 s) |

Read as time to the same objective: after a move the entry has a better design than the baseline's at +120 updates
after 0.63 s instead of 3.00 s on the footbridge (x4.8), within 0.2 s instead of 1.3 to 1.9 s on base and corners,
and after about 1.7 s instead of 3.08 s on the deck (x1.8: there the whole structure is rebuilt, and with 40 coarse
updates after the move the full grid does most of that). On the openings of base and corners the entry is far below
the baseline's J(348) at update 348, in 43% of the time. The openings of deck and footbridge are the weak points: on
the deck the entry reaches a given J in 1.5 to 2.8 times less time and ends the opening 0.13% above the baseline's
J(348) (2.11 s against 3.94 s); on the footbridge the factor is 1.5, and the entry does not get below the baseline's
J(228) = 4.0612 before the first drag starts at update 230 (it is at 4.0694 there, after 0.93 s; with only 28
full-grid updates between its hand-back and that drag). A coarse opening of 120 updates instead of 200 would be
better for the footbridge and worse for base and corners (measured with an earlier commit: footbridge 4.0572 at
update 228 after 1.55 s; base and corners 5.6415 and 4.6871 at update 348 instead of 5.6188 and 4.6699). I kept one
length for all scenes.

Two more things about the J column of the trace:
- The J of a state with an energy error underestimates the objective by that error. The entry lets the design move
  in sparse updates up to the gate's tolerance (1% of the compliance), where 2beff76 went dense above a quarter of
  it, so its J column swings more: on the deck's plateau between 4.304 and 4.311 around the baseline's flat 4.308.
- Before points 7 and 8 of the update scheme, the measured error r.z sometimes jumped to 10 to 200 times the
  tolerance for one sparse update (see there). In the measured sessions such readings above 10 times the tolerance
  are left in 3 of the deck's 448 full-grid updates (14, 219, 229), none on the other scenes; they cost one sparse
  update each instead of three dense ones.

### The page (estimated from headless Chromium; a browser window was not measured)

`scratch/fable/contest/rate.mjs` (playwright, `?readback=1`, 14 s from the first update, 512x256x256; the entry's
columns of both tables re-measured with the hand-in build, with its interpolated coarse view):

| | 2beff76 | entry |
| --- | --- | --- |
| corners: frames/s | 24 to 27 | 56 to 60 |
| corners: updates/s, coarse grid / full grid | 38 to 46 / 24 | 127 to 231 / 98 to 147 |
| corners: update number after 14 s | 389 | 1965 |
| footbridge: frames/s | 24 to 31 | 52 to 58 |
| footbridge: updates/s, coarse grid / full grid | 38 to 44 / 24 | 112 to 218 / 64 to 98 |
| footbridge: update number after 14 s | 383 | 1233 |
| time from navigation to the first update | 2.3 to 2.8 s | 2.3 to 2.8 s |

A drag of the load on the page (`scratch/fable/contest/drag.mjs`: corners at 512x256x256, the load's handle pulled
down for 2 s after 330 updates, then released):

| | 2beff76 | entry |
| --- | --- | --- |
| during the drag: frames/s | 18 to 28 | 54 to 62 |
| during the drag: updates/s | 13 to 25 (full grid) | 143 to 323 (coarse grid) |
| in the 4 s after the release: frames/s | 19 to 25 | 54 to 60 |
| in the 4 s after the release: updates/s | 20 to 28 | on the full grid within 0.5 s, 116 to 139 there |

One change of the page itself is in these figures: its frame-rate window now starts when the scene is ready. Before,
the first window included the frames of the set-up, which read as dropped frames and cut the GPU budget per frame
from 14 to about 11 ms for the first seconds of every scene.

On a 128x64x64 grid with 16 updates per frame the page reaches about 800 updates/s: 1.2 ms of CPU and launch cost
per update remain (about 200 direct dispatches).

Stills, baseline left, entry right: the end of the opening in `scratch/fable/contest/stills/final/open_pairs.png`,
the end of the sessions in `scratch/fable/contest/stills/final/all_pairs.png`. The topologies are the same on all
four scenes at both times.

**How many coarse updates after a move.** That equivalence is why `coarseOnMove` is 40. Until 15:50 UTC the entry
ran 100 coarse updates after a move, which is faster, but then the coarse grid settles the layout after a large
move: the deck ended with unequal arches (the front one half as high, about seven hangers on it instead of ten) at
a settled J 2.4% below the baseline's. That is the layout of the half-resolution problem, not something the
hand-over adds: the 2beff76 solver run on a 256x128x128 grid ends the session with the same unequal arches
(`scratch/fable/contest/stills/adapt/deck_256grid.png`; close-up of the deck for the baseline, 60 and 100 in
`.../stills/adapt/deck_closeup.png`). Base, corners and footbridge kept their topologies with 100.

| coarse updates after a move (`coarseOnMove`) | 40 (the entry) | 60 (one round, without points 8 and 10 to 14) | 100 (without points 8 and 10 to 14) |
| --- | --- | --- | --- |
| sessions, GPU s: base / corners / deck / footbridge | 2.36 / 3.21 / 5.75 / 6.34 | 3.06 / 3.78 / 5.56 / 7.69 | 2.91 / 3.63 / 5.18 / 5.63 |
| settled J | 5.6584 / 4.6977 / 4.4086 / 4.5004 | 5.6553 / 4.6984 / 4.3816 / 4.5108 | 5.6507 / 4.6940 / 4.3118 / 4.4970 |
| the deck's arches after the drag | nearly equal, as the baseline's | the front one lower | the front one half as high |
| time to the baseline's design at +120 updates after the move: deck / footbridge | x1.8 / x4.8 | | x4.1 / x6.7 |

If the owner prefers the faster variant and accepts the deck's other layout, it is `DemoOptions::coarseOnMove = 100`
(`--set coarseOnMove=100`, `?move=100`); its three-round measurements are in `scratch/fable/contest/fin3/entry`
(report: `fin3/report.md`). The footbridge loses most with 40 because the full grid takes over between its three
moves, which are 76 and 116 updates apart in the script.

## Checks (the hand-in commit, built from a clean worktree)

- `cpp/tests/check.sh`: all 25 fingerprints match. The 17 of 2beff76 are unchanged; eight cases are new:
  `64x32x32_{base,deck,footbridge}_move` (coarse opening with a second level, coarse grid on moves, hand-back
  options, `stateEvery`, `coarseVoidStrip`, `sparseStay`, `sparseRings 1`, `sparseRebuildRatio`, `sparseCoarseMasks`),
  `128x64x64_base_sparse_cmask` (`sparseCoarseMasks`; also set in `64x32x32_footbridge_move`) and
  `64x32x32_base_adapt` (`coarseAdaptTol`, an option that is off in the demos),
  `128x64x64_base_sparse_noblurmask` (`128x64x64_base_sparse` with `sparseBlurMask` off: the same fingerprints; all
  other sparse cases run with it), and `128x64x64_base_sparse_switch` (the sparse solver with updates that skip the
  state step, switched off after 150 updates: point 11's pending update of the coarse levels; fingerprints from the
  commit before point 11), and `128x64x64_base_sparse_toggle` (the sparse solver with every demo option, switched
  off and on twice with a move of the load in between: the states that points 11, 13 and 14 keep on the GPU;
  fingerprints made with fcc84de, the build before points 10 to 14. Two more sessions of this kind, with other
  update counts, moves and a 64x32x32 grid, gave the same hashes in both builds).
- `cpp/tools/build_web.sh --check`: up to date. `node cpp/tests/page_check.mjs 128`: passed.
- Page text: 3d.html describes the 200-update coarse opening, what is drawn while the coarse grid runs (its design
  interpolated linearly to the display grid, `?coarseview=blocks` for the blocks), the hand-back, the coarse grid on
  moves (with the coarse deck's thickness and the void strip), sparse updates including the stay rule and the rebuilds
  of the active parts, the margin around them for the gradient's smoothing and the one pass over the whole grid after
  each new layout of the parts, the dense refresh at every sixteenth CG step and the skipped state steps. `cpp/README.md` documents every new option.
- Stress sessions of `topopt_solver_trace` (drags of 10 to 390 updates during the opening, across a hand-back,
  right after one; five of them and the footbridge's session repeated with the hand-in build, with the same final
  J as before points 10 to 14): no non-finite J, at most 19 closed-gate full-grid updates in a row, designs recover.
- `scratch/fable/contest/soak.mjs` (the page in headless Chromium: random drags of the load, the spline handles
  and the clearance box and scene switches; 27 runs with 1032 actions in all, the last four (one of 70 actions at 512x256x256) with the hand-in
  build, at 256x128x128, 384x192x192 and 512x256x256): the updates always advance, J stays
  finite, 56 to 62 frames/s, console clean. `page_check.mjs` also passes at 256 and with `?sparse=0`,
  `?coarse=0&move=0` and `?coarseview=blocks`.

## Known issues and limits

- Deck and footbridge opening: the full grid takes over at 0.6 s and needs 20 to 50 updates to work off the
  difference between the coarse and the fine model (the coarse deck is one coarse cell thick). In time to the same
  objective the entry gains only 1.4 to 2.7 times there (see "The objective of the design itself").
- After a large move the full grid does most of the rearrangement (that is the price of its layouts): on the deck
  the time to the baseline's design at +120 updates is only 1.8 times shorter.
- The first updates after a hand-back are dense and cost 20 to 40 ms each at 512: the page drops a few frames
  there, now after every drag that is followed by a pause of 40 updates.
- While the coarse grid runs (the opening, a drag and 40 updates after it), the page shows that grid's design
  interpolated linearly between the coarse cell centres (`DemoOptions::coarseShowLinear`; the recorder likewise,
  `--coarse-view`). This is the owner's decision, passed on at 17:25 UTC: until then the default was every coarse
  cell as eight cells, which looks ribbed; that view remains as `?coarseview=blocks`
  (`scratch/fable/contest/pageshots/cv_default_vs_blocks.png`: default left, blocks right). The solver does not
  depend on it: it only sets what `phi()` holds for the display during coarse phases. The library's default
  (`SolverParams::coarseShowLinear`) is unchanged, so the fingerprints of the cases with coarse phases are too.
- The footbridge's and the deck's full-grid updates cost 9 ms, so the page runs one to two per frame there.
- The deck after its pad drag is the reason for the deck's x1.84: the load then sits on a stretch of the deck that
  nothing supports yet, and the state is slow to converge there on either grid. The coarse grid's gate is closed in
  48 of its 52 updates of that phase (it takes 4 design steps), and after the hand-back the full grid takes 14
  closed-gate dense updates in a row (0.41 s) before its first design step and 18 more among the next 35 while the
  design rearranges: updates 400 to 450 cost 1.2 s of the session's 5.8 s. My reading, not tested: waiting for the coarse
  gate would not help, since it opens just before the hand-back and the full grid's deck (half as thick) bends
  differently; what helps is more design work on the coarse grid, which costs the equal arches (see above).
- What a sparse full-grid update with a state step consists of on the deck now (`topopt_solver_profile --scene deck
  --n 256 --at 300 --sparse 1 --raw`, measured, every kernel in a pass of its own): the state step on the active
  tiles 4.25 ms (five passes over the displacement fields at about 500 GB/s, the memory bandwidth), level 1 0.7 ms
  (1.3 before point 14), the levels below 0.35 ms, the coarse levels' update with the factorization 0.33 ms, the
  gradient 0.40 ms (0.55 before point 13) and its smoothing 0.84 ms (1.35 before point 10), the rest of the design
  step 0.78 ms on the active tiles. What is left to take is on the full grid's active tiles themselves: their unit
  is 16 cells, while the bricks that hold material are 4.
- Points 10, 13 and 14 pay on large grids only. Measured with the hand-in build against itself with
  `--set sparseBlurMask=0` (which switches the three off): at 512x256x256 the sessions take 18 / 8 / 5 / 7% less GPU
  time with them (base / corners / deck / footbridge), at 384x192x192 4 / 2 / 1 / 2% less, at 256x128x128 1 to 4%
  more (their bookkeeping is a few small kernels per update, and an update costs about 1 ms there). The results are
  the same in all these runs (every trace column but the time, and the final designs, also at 192x96x96). I left
  them on at every size: the fingerprint cases, which are small grids, would not cover them otherwise.
- Memory is unchanged (2.9 GiB, 4.0 GiB on the footbridge); 1024x512x512 does not fit in 16 GB (dense storage).
- The guard relies on WGSL's rule that `workgroup_id` and uniform-buffer values are uniform (an early return before
  `workgroupBarrier()` is then allowed). Checked with Dawn's Tint natively and in Chromium; not on other browsers. The masks
  of points 10, 13 and 14 return early on values read from read-only storage buffers, which the same rule covers
  (accepted by Tint; same caveat).
- The page figures are from headless Chromium with the readback path. In a window the compositor shares the GPU.

## What I tried and dropped (measured)

- Quarter-resolution start (`coarseStart2`, kept as an option, off): reaches the baseline's J(348) sooner and
  settles 1% lower, but the designs are visibly simpler (base: 3 holes instead of 5).
- Keeping the CG search direction across design steps: the gate stays closed in 446 to 673 of 700 updates.
- **More of the work on the coarse grid: faster by the objective, but simpler designs.** The coarse grid keeps
  finding layouts of lower objective for a long time (the cantilever's coarse objective still falls by 0.05% per
  20 updates after 320 updates). With 200 instead of 100 coarse updates after a move the deck's frozen design is at
  J = 4.306 one second after the load drag (with 100: 4.37 after 2.2 s; baseline: 4.58 after 3.1 s), and with an
  adaptive end of the coarse phases (`coarseAdaptTol = 5e-4`: a phase ends when the coarse objective changes by less
  than 0.05% over 20 updates twice in a row; opening 100 to 400 updates, after a move 60 to 300) the four sessions
  take 2.29 / 2.56 / 3.79 / 4.88 s of GPU time and settle at 5.6370 / 4.6730 / 4.2728 / 4.4970. But the layouts that
  the coarse grid settles into have fewer members than the full grid's: the cantilever ends with three holes instead
  of five, corners loses braces, the deck's two arches come out unequal
  (`scratch/fable/contest/stills/adapt/all_triples.png`: baseline, entry, adaptive). That is the degradation the
  rules exclude, so both are off: the demos keep 200 coarse updates in the opening and 40 after a move, which give
  the baseline's topologies on all four scenes. `coarseAdaptTol` stays in the code as an option
  (`?adapt=5e-4&coarse=400&move=300` on the page) with its readback (`Solver::pendingDecision`), in case the
  owner prefers those designs.
- Coarse levels 1 to 3 holding their nodes outside the active set (`sparseCoarseMasks = 3`; one level is in the
  entry): 84 closed-gate full-grid updates on the footbridge instead of 14. Two levels: no better than one.
- A coarse footbridge deck with reduced stiffness (to match the bending stiffness of the real deck, which is half
  as thick as a coarse cell): the opening gets worse (J of the design at update 228: 4.0656 -> 4.0707 to 4.0801).
- Sparse updates on the coarse grid: base 8% faster, corners, deck and footbridge 1 to 3% slower.
- A larger skip tolerance for the state step (0.1, 0.2 instead of 0.05), a state step only every 4th update, a stay
  factor of 8: within 3% either way. A dense refresh every 24th or 32nd state step: up to 8% faster on the deck,
  but its settled J is 0.8% higher.
- A faster coarsest-level factorization (it costs 0.3 ms of every 2.6 ms coarse-grid update, and the coarse grid
  is where most checkpoints of the primary metric are reached): with the pivot's root worked out by every thread,
  which saves one barrier stage per column, it took 0.28 instead of 0.29 ms, and all fingerprints changed in the
  last bits (the compiler then turns x / sqrt(y) into a multiplication by the inverse root). Reverted.
- A higher limit for the active fraction of sparse updates (`sparseMaxActive` 0.8 and 0.95 instead of 0.6), for the
  deck's dense phase after its drag (68 to 76% of the tiles are active there): 73 instead of 79 dense updates, the
  session's time unchanged within the noise of one round (6.07 s). It is the closed gate that keeps that phase dense.
- K-cycle state step for closed gates (inner CG on multigrid level 1): 1.7x fewer closed-gate updates at 1.4x the
  cost. A stale coarsest-level factorization: more closed-gate updates on the deck (118 -> 141).
- Larger design steps (`scaleMax`, `sdsTau`): no effect on the trajectory; the surrogate limits the step.
- Gradient and smoothing passes on the active tiles only: I had estimated that their reach of 10 cells makes the
  tile set 70 to 85% of the grid, for a gain of about 5% of a sparse update, and left it. Built in the last hours
  for five of the six smoothing passes (point 10): measured 2 to 3% of a sparse update on corners, deck and
  footbridge, 9% on base (18% of its updates without a state step).
