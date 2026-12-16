# Handoff: speeding up many-interval B-spline solves in DESC

Written 2026-12-16 by the session running the "Compare splines with L=24 Zernike on
high-resolution examples" thread. That thread keeps running comparison solves on branch
`bspline-highL-comparison`. This handoff is for a separate session that continues the
speed-up work on its own branch, on its own machine.

## Goal (Dario's words, paraphrased)

Use the B-spline radial basis in DESC to get high radial resolution more cheaply than a
high-order Fourier-Zernike basis (high L). The speed-up work should make the spline solve
cheaper per iteration and in total, so that a many-interval spline beats Zernike L=24 on
time at the same accuracy.

## Where to start

- Repo: `PlasmaControl/DESC`.
- Start from branch `bspline-highL-comparison` at the commit that adds this file (see
  `git log -- bspline_comparison/HANDOFF_speedup.md`).
- Work on a new branch **`bspline-speedup`** made from that commit, and push only there.
  Don't push to `bspline-highL-comparison` (the comparison thread pushes results there
  after every run) or to `bspline-radial-basis`.
- Setup: `pip install -e .` in the repo (installs jax, scipy, h5py, interpax, etc).
  Machine used here: 4 cores, 15 GB RAM, no GPU, Python 3.13.
- Earlier study (Nov 2026): artifact "DESC Spline Basis Study",
  https://claude.ai/artifact/EXn1kRz4BWjFydfT3zVbh3. Its main findings: the rho^m
  prefactor (`spline_axis_power="full"`) is needed; degree 7 matches Zernike L=12 force
  error on W7-X at about 2.3x the time, mostly because of 2x more collocation nodes; the
  grouped Jacobian plus block Cholesky only pays off when intervals >> degree+1.
- The other chat's speed-up study had pushed nothing new to `bspline-radial-basis` as of
  2026-12-16 16:30 UTC (head still `93c16a5`, which adds
  `bspline_comparison/wip_cholesky_tuning.patch`, unapplied because a test in
  `tests/test_bspline_basis.py` fails with it, results off by up to 19%). Fetch that
  branch again before starting, in case it has moved.

## What was built on `bspline-highL-comparison` (all committed and pushed)

1. **High-m radial cut** in `desc/basis.py`, `BSplineDoubleFourierBasis(radial_cut=...)`.
   For each |m| = 1..M it drops the leading radial functions whose support ends at or
   before `radial_cut * m / M` (never the last one). Stored as `self._drop` (tuple), with
   helpers `_num_radial_full`, `_shift_l(l, m)`; `num_radial`, `radial_support`, `radial`
   use the shifted index. Included in `__hash__`, `__eq__`, `_io_attrs_`,
   `_static_attrs`. Exposed as `Equilibrium(spline_radial_cut=...)` in
   `desc/equilibrium/equilibrium.py`.
2. **`SplineConcentricGrid`** in `desc/grid.py`: takes the radial nodes (Gauss points per
   interval) and uses 2*mres+1 poloidal nodes per surface with
   mres = max(min(m_min, M), ceil(M * min(1, rho / cut))). `_default_force_grid` in
   `desc/objectives/_equilibrium.py` uses it for a spline equilibrium with
   radial_cut > 0; otherwise the old tensor LinearGrid with Gauss points per interval.
3. **Block-by-block constraint null space**, `_block_svd_inv_null` in
   `desc/objectives/utils.py`, used by `factorize_linear_constraints` when any thing has
   `radial_basis == "bspline"`. It splits the constraint matrix into connected components
   of its row/column graph (scipy csgraph), does an SVD per component, gives untouched
   columns identity null vectors, and orders null vectors by their first nonzero column.
   Before this, one global SVD mixed unrelated modes in the null vectors (e.g. R(0,0,0)
   and R(1,0,0) with R(3,-7,-2), coefficients about 0.5), which destroyed the banded
   structure of the projected problem.
4. **`Equilibrium.change_resolution` for splines** is a no-op when nothing changes
   (otherwise still NotImplementedError), so DESC's `_add_pressure` / `_add_shaping`
   continuation steps run on spline equilibria.
5. Tests in `tests/test_bspline_basis.py`: `test_bspline_radial_cut`,
   `test_spline_concentric_grid`, `test_block_svd_inv_null`. All 8 tests in the file
   pass (about 80 s).

## Measured results (NCSX unless stated; stored solution L=24 M=12 N=8 NFP=3, 1443 modes)

- **Zernike L=24 baseline** (L_grid 36, 4750 nodes, 3878 reduced variables, dim_f 9500,
  tr "qr"): 27.6 s per iteration; Jacobian about 12 s with 3878 JVPs.
- **Spline degree 3, 16 intervals, 2 Gauss points per interval, full cut (cut=1)**:
  2278 modes, 8450 nodes, dim_x 6375, dim_f 16900, tr "banded".
  - Before the block null space: 199 s per iteration. Jacobian only 14-16 s (2356
    JVPs), but the banded structure had span 16, so 2 blocks of 6163: normal blocks
    8 s, Cholesky 12 s, 50 CG iterations 55 s.
  - After: span 4, 6 blocks of 1758: normal blocks 3 s, Cholesky 1.4 s, trust-region
    step 1.8 s, Jacobian 13.5 s. Step linear algebra went from about 180 s to about 6 s.
  - Full solve from the stored surfaces (zero-pressure stage 25 iterations, then full
    pressure 100): 3124 s, 125 iterations, about 25 s per iteration. Cost levelled off
    about 30 iterations into the full-pressure stage.
  - **Accuracy was bad**: volume force error 1.43e-2 against 1.73e-3 for the stored L=24
    (8x worse), surfaces off by up to 2 cm, iota off by up to 3.9%. A check of the solved
    equilibrium on finer grids (`diag_alias.py`) showed the error is radial, not angular.
- **The full cut is too aggressive.** Fitting the stored NCSX into each basis
  (`experiments.py ... fitonly=1`) and measuring the volume force error of the fit:
  degree 3 / 16 intervals: cut=1 gives 0.318, cut=0.5 gives 0.0377, cut=0.25 gives
  0.0377. So cut=0.5 loses nothing against 0.25. Other layouts at cut=0.5 (modes, fit
  force error): degree 3 / 24 intervals 4407, 1.67e-2; degree 5 / 12 intervals 2931,
  6.6e-3 (best); degree 5 / 8 intervals 2130, 2.9e-2; degree 3 / 8 intervals 1883, 0.136;
  degree 7 / 6 intervals 1917, 4.7e-2. A natural better rule: drop a function for mode m
  when its support ends below eps^(1/m) (rho^m < eps), e.g. eps = 1e-3, instead of the
  linear cut*m/M.
- **12 intervals is too few for degree 5 to keep the Jacobian cheap**: `probe_span.py`
  gives 4943 grouped columns (span 6) for degree 5 / 12 intervals / cut 0.5, against 2548
  (span 4) for degree 3 / 16 intervals and 3878 JVPs for Zernike L=24. The degree 5 / 12
  solve runs at about 80 s per accepted iteration (about 2 function evaluations each).
- **HELIOTRON** (stored L=24 M=12 N=3 NFP=19, 598 modes, iota prescribed): Zernike L=24
  outright solve from DESC's default initial guess, 300 iterations (hit the limit),
  1175 s, about 4 s per iteration, force error 2.75e-4 against 3.0e-4 stored, surfaces
  within 3 mm.

## Scripts (all in `bspline_comparison/`)

- `experiments.py NAME LABEL key=val...`: one solve. Keys: `L`, `degree`, `nq`,
  `axis_power` (`full`), `cut`, `init=stock` (fit the stored solution),
  `pstages=0,1` (zero pressure then full), `stage_maxiter`, `maxiter`, `tr=qr|banded`,
  `basis=zernike` (with `L`, `L_grid`), `fitonly=1` (fit and report only).
  `experiments.py NAME LABEL --diagnose FILE` diagnoses a saved equilibrium. Results go
  to `experiments_NAME.json` and `exp_NAME_LABEL.npz`; equilibria to `eq_NAME_LABEL.h5`.
- `probe_cost.py NAME degree intervals nq tr [axis_power] [cut] [iters]`: seconds per
  iteration over a few iterations (degree 0 = Zernike, L=intervals, L_grid=nq).
- `probe_profile.py NAME degree intervals nq [axis_power] [cut] [chunk] [la]`: time one
  residual, one Jacobian, and with `la` the parts of the banded linear algebra.
- `probe_span.py NAME intervals degree cut`: span and colour (JVP) count of the banded
  structure.
- `diag_alias.py FILE`: force error of a saved equilibrium on its own collocation grid
  and on finer radial and angular quadrature grids.
- `bench_structure.py` (earlier study): dense vs grouped Jacobian, QR vs block Cholesky.
- Example: `python probe_profile.py NCSX 3 16 2 full 0.5 600 la`.

## Still open

From the original seven-method list:
1. Fewer collocation nodes: partly done (SplineConcentricGrid). Open: fewer Gauss points
   per interval for high degree; check aliasing, since the error in the degree 3 / 16
   run was radial.
2. Fewer radial functions for high m: done as radial_cut, but the linear rule needs to
   become the eps^(1/m) rule above, then re-check fit error and colour count.
3. Interval-local transforms: not started. The residual and Jacobian still use global
   transforms.
4. Fewer iterations: not started. In the runs here the cost levels off well before the
   iteration limit (NCSX degree 3 / 16: about 30 iterations into the full-pressure stage
   of 100); a relative stopping rule or a better start would save most of the time.
5. Block Cholesky tuning: `wip_cholesky_tuning.patch` on `bspline-radial-basis` is
   unapplied and breaks a test; not touched here.
6. GPU: no GPU on this machine.
7. Matrix-free CG: not started; with span 4 the direct banded solve is already cheap
   (about 6 s), so the Jacobian (13.5 s) and the number of JVPs are now the main cost.

What I'd try next: the eps^(1/m) cut; reduce JVP count for degree 5 (more intervals per
degree, or colouring that exploits the cut); stop on relative cost change; then
interval-local transforms.
