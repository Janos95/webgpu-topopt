# Phase-field topology optimization on WebGPU — 2D prototype

**Live demo:** https://janosmeny.com/webgpu-topopt/ — 2048×1024 elements (4.2M DOF), left edge clamped,
drag the load segment and the structure re-routes in real time (needs WebGPU; `?ny=512` for a smaller grid).

How a frame works (`SingleLevel` in `src/multilevel.js`): 1 design update on the single 2048×1024 grid, with
- 2 warm-started PCG steps with a Galerkin geometric-multigrid V-cycle (displacement)
- the complementary-energy upper bound on compliance, a Helmholtz-preconditioned design direction
  (scalar multigrid on the design grid), 4 step lengths evaluated on the bound and the best picked on the GPU,
  an adaptive step scale, and a gate that blocks design moves while the displacement is inaccurate

Demo settings that remove artifacts (black islands, thin void strips along growing fronts): `emin: 1e-3` (void-supported
loads stay solvable in fp32, so the gate does not freeze the design), `stateSteps: 2` (the state keeps up with a moving
load), `mmMove: 0.3` (larger per-element steps split growth fronts into bands). 1 update per frame (~12 ms at 2048×1024).

A cascadic coarse design level (`Cascade`, 256×128 leading topology changes) converges faster at first but ends in
worse local optima (512×256: J 1.580 vs 1.523; 2048×1024 after 60 s: 1.604 vs 1.507), so the demo does not use it.
- no CPU round trips: one command buffer per frame

Matrix-free Q1 elasticity, Galerkin geometric-multigrid-preconditioned CG, and a phase-field objective
`J = C/C_ref + ν·vol + γ·perimeter(ε)`, all in WGSL compute shaders. The same module (`src/topopt2d.js`)
runs in the browser or in Node via Dawn (`webgpu` npm package).

## Optimizers compared
| key | design step | state per update |
|---|---|---|
| `lbfgs-tight` | projected L-BFGS + Armijo line search (baseline) | PCG to ‖r‖/‖f‖ < 1e-5 at every trial |
| `lbfgs-1cycle` | projected L-BFGS, unit step, move limit 0.1, no safeguard | 1 warm-started PCG step |
| `mm-tight` | majorize–minimize on the complementary-energy upper bound Σ w_e/t_e | tight PCG |
| `mm-1cycle` / `mm-2cycle` | same MM step + GPU-side gate (no move while ‖r‖/‖f‖ > 0.02) | 1 or 2 warm PCG steps |

The MM step uses the bound `C(φ') ≤ Σ_e E_e² s_e / E(φ'_e)` (old stress is still equilibrated), evaluates 4 diagonal-Newton
step lengths on the bound in one pass and picks the best on the GPU — no line-search solves, no CPU round trip.

## Running
```
npm install && uv venv .venv && uv pip install --python .venv numpy scipy matplotlib pillow
node bench/experiment.mjs jump mm-1cycle          # scenarios: jump, drag (bench/scenarios.js)
.venv/bin/python tools/truth.py out/exp/jump_256x128   # exact fp64 objective of every frame
.venv/bin/python tools/video.py out/exp/jump_256x128 out/videos/jump.mp4 "title"
node bench/perf.mjs 128x64,256x128,512x256,1024x512,2048x1024 gs
.venv/bin/python tools/summary.py
```
Checks: `test/check_solver.mjs` + `.py` (GPU vs scipy direct solve), `test/check_matvec.mjs` + `.py` (operator, diagonal, Galerkin).

## Notes learned the hard way
- Keep the Dawn GPU instance referenced (`globalThis`) — if it is garbage-collected, dawn.node segfaults.
- fp32: element products are formed from displacements relative to the element's first node (K_e kills translations).
  Without it the fp32-rounded K0 behaves like a spurious ground spring and compliance is off by ~1e-3.
  With it, GPU compliance matches an exact fp64 solve to ~2e-5.
- Near-mechanisms (load carried only through E_min void right after an edit) hit an fp32 floor of a few % true residual;
  exact objective values are therefore computed offline in fp64 from the recorded frames.
- Coarsest-level Cholesky: right after an edit the coarse problem can be numerically singular in fp32 (negative Schur
  pivots → factor entries ~1e30 → NaN). Pivots below 1e-4 of the original diagonal now decouple that coarse dof.

## Edit settling time vs resolution (`bench/recovery.mjs`, jump edit, mm-1cycle)
| grid | ms/update | time to within 1% after the edit |
|---|---|---|
| 256×128 | 1.3 | 1.3 s |
| 512×256 | 1.8 | 5.6 s |
| 1024×512 | 2.9 | not within 25 s |
| 2048×1024 | 9.1 | not within 60 s (not converged before the edit either) |
Updates are fast at every size; the number of updates an edit needs grows with resolution (interfaces move ~1 cell per update).
