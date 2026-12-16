# B-spline speed-up results (branch `bspline-speedup`)

Machine: 4 cores, 15 GB, no GPU, Python 3.13, jax 0.12. NCSX, stored L=24 M=12 N=8.
Spline case unless stated: degree 3, 16 intervals, 2 Gauss points per interval,
`axis_power="full"`, `radial_cut=0.5` (3179 modes, 11825 nodes, dim_x 9078, dim_f 23650).
Zernike L=24 baseline (L_grid 36): 4750 nodes, dim_x 3878, Jacobian 10.3 s here
(3878 JVPs, 2.6 ms each), 27.6 s per iteration in the handoff.
Scripts: `bspline_comparison/speedup/`.


## Summary (NCSX, 2026-12-16)

Against Zernike L=24 at the same force error, degree 5 with 16 intervals and 3 Gauss
points per interval now costs about the same: 2242 s vs 2298 s for 25+75 iterations
(force error 1.738e-3 vs 1.736e-3), 1492 s vs 1175 s for 25+40 (1.756e-3 vs
1.747e-3). Timing noise on this machine is about 15 percent, so this is a tie, not a
win.

| method | result |
|---|---|
| interval-local Jacobian (factored chain rule, per-interval layout) | 356 s -> 171 s on the 10-iteration test; 8.4 -> 6.7 s per degree 5 Jacobian |
| Cholesky tuning (block banded, one interval per block) | 171 s -> 138 s on the same test |
| fewer collocation nodes (2 points per interval) | 25 percent faster per iteration, force error 0.13: not usable |
| fewer radial functions at high m (eps^(1/m) cut), degree scan | 3 to 5 percent fewer functions: not worth it; degree 5 with 16+ intervals or degree 7 with 12 fit close to the floor, degree 3 does not |
| fewer iterations | 40 instead of 75 at full pressure loses under 1 percent for both bases; continuation and scaling not tested |
| matrix-free CG | no preconditioner survives a new Jacobian: not useful |
| GPU | not tested, no GPU here |

Not checked: other equilibria than NCSX, degree 7 with 12 intervals as a solve,
repeat timings, coarse-to-fine continuation, GPU.

## 1. Factored Jacobian (exact chain rule over separable basis factors)

`desc/optimize/_bspline_factored.py`. The force residual at each node depends on the
coefficients only through 26 field values (R, Z, lambda and derivatives) and, for a
current-constrained equilibrium, the surface quantities iota and iota_r. One
`jax.linearize` gives d(residual)/d(field) per node; each colour column is then
sum_k d f/d field_k * radial * poloidal * toroidal factor, plus the surface-average
term. Colours are now grouped per (parameter, m, n) so each column is one Fourier mode.
Falls back to the JVP path with a warning if the objective is not a single ForceBalance
or the one-time check against a JVP fails.

- Exact: max relative difference against the JVP Jacobian 9e-16 (8 intervals),
  1.3e-15 (16 intervals).
- Jacobian 17.0 s -> 1.8 s (16 intervals, 2828 columns instead of 2548 JVPs; the
  per-mode grouping adds 11% columns but each costs almost nothing). One-time build
  about 18 s.
- Same trick would also speed up the Zernike Jacobian (not done; fairness note).

Timed solve with the factored Jacobian (`timed_solve.py NCSX 3 16 2 0.5 15 pst=0,1
stage=10`, from the stored solution): stage 0 (zero pressure) 10 iterations 356 s,
stage 1 (full pressure) 15 iterations 379 s, 25 s per iteration, F_norm 9.5e-3 after 25
iterations (stored L=24: 1.73e-3; not converged). Where the time goes in stage 0:
trust-region step 243 s (75 Cholesky factorizations at 1.9 s, 75 PCG solves, 8 rejected
steps), normal blocks 50 s, Jacobian 26 s. So the step linear algebra is now the
bottleneck.

## 2. Per-interval data layout, faster block solves, reused factorizations

`desc/optimize/_bspline_structure.py`.
- The compressed Jacobian is stored per radial interval (rows of the interval x the
  columns active there). J@v and J.T@u become batched dense products: 0.18 s -> 0.014 s
  each. Normal blocks 5.1 s -> 3.6 s.
- Block Cholesky unrolled over blocks, kept as separate per-block arrays and with
  explicit inverses of the diagonal blocks: a solve with the factor 0.19 s -> 0.013 s
  (the old scan copied every 29 MB block out of the stacked array).
- The trust-region step keeps its factorizations and the alpha=0 step on the Jacobian,
  so the steps after a rejected one reuse them, and a factorization whose shift is within
  10x of the wanted one is reused as the CG preconditioner (a few CG iterations at
  0.055 s each instead of a 1.8 s factorization). The secular-equation derivative is
  then computed with CG too, so the alpha iteration keeps its convergence.

Timed solve, stage 0 only (zero pressure, 10 iterations, from the stored solution,
`timed_solve.py NCSX 3 16 2 0.5 10 pst=0`): 356 s -> 171 s, same iterations (10) and
function evaluations (19), final cost 1.4277e-6 vs 1.4286e-6. Factorizations 75 -> 27,
trust-region step 243 s -> 86 s. Per iteration now: Jacobian 2.5 s, normal blocks 3.6 s,
trust-region step 8.6 s.

## 3. Block banded normal equations with one interval per block

Blocks are now the variables whose support starts in one interval (exact sizes, no
padding), and J.T@J is block banded with `span - 1` blocks below the diagonal (was
block tridiagonal with `span - 1` intervals per block, padded to the largest block).
Only the blocks on and below the diagonal are formed. The band Cholesky is unrolled
over blocks with separate arrays.

- Degree 3, 16 intervals: normal equations 3.6 s -> 1.5 s, factorization 1.55 s ->
  0.88 s.
- Timed stage 0 (10 iterations): 171 s -> 138 s, same iterates (19 function
  evaluations, final cost 1.42767e-6). Zernike L=24 on the same 10 iterations: 229 s,
  15 function evaluations, but force error 1.6e-3 against 1.46e-2 for this spline.

## Tried and dropped: reusing a factorization from an earlier Jacobian

Using the last factorization (from the previous accepted iterate) as the CG
preconditioner for the new Jacobian. The new Jacobian differs too much: CG did not
converge in 300 iterations at small shifts (`speedup/lagtest.py`), and the timed
stage got slower (171 s -> 205 s). Patch kept in `speedup/lagged_factorization.patch`.

## Accuracy: the spline layout matters more than the per-iteration cost

Fit of the stored NCSX L=24 solution into each basis (`experiments.py ... fitonly=1`,
cut 0.5, volume force error of the fit; the stored solution itself is 1.73e-3, which is
the floor of this test):

| degree / intervals | modes | fit force error |
|---|---|---|
| 3 / 16 | 3179 | 3.77e-2 |
| 3 / 24 | 4407 | 1.67e-2 |
| 3 / 32 | 5720 | 3.02e-2 |
| 5 / 12 | 2931 | 6.57e-3 |
| 5 / 16 | 3579 | 2.72e-3 |
| 5 / 24 | 4824 | 1.91e-3 |
| 7 / 8 | 2343 | 5.81e-3 |
| 7 / 12 | 3195 | 2.14e-3 |

Degree 3 does not get there by adding intervals (the force needs second derivatives,
and the fit gets noisier with small intervals). Degree 5 with 16 or more intervals, or
degree 7 with 12, gets close to the floor. Degree 7 with 8 or 12 intervals is nearly
dense (the support of every function covers most intervals), so it gets no help from
the band structure.

## Fewer radial functions at high m: eps^(1/m) cut vs linear cut

Counting radial functions summed over |m| for the rho^m prefactor basis, with the
current linear cut (0.5) against a cut where interval e is dropped for poloidal number
m once rho_e^m < eps:

| degree / intervals | linear 0.5 | eps 1e-3 | eps 1e-4 | eps 1e-6 |
|---|---|---|---|---|
| 3 / 16 | 373 | 355 | 383 | - |
| 5 / 16 | 420 | 406 | 430 | 450 |
| 5 / 24 | 566 | 540 | 584 | - |

The two cuts keep about the same number of functions (3 to 5 percent apart), so a
basis change is not worth it. Not implemented.

## Matrix-free CG

A matrix-free solve needs a preconditioner that works across Jacobians, and the lagged
factorization test above shows the factor from one Jacobian does not precondition the
next. Without one, CG on J at the small trust-region shifts needs hundreds of
iterations at about 0.05 to 0.09 s each, which costs more than forming and factoring
the banded normal equations (0.9 s to 1.9 s per factor). The solver already uses CG
through J (not J.T@J), preconditioned by the current factor, for the shifts that
reuse a factor. No further change.

## The Cholesky tuning patch on bspline-radial-basis

`wip_cholesky_tuning.patch` merges tridiagonal blocks by a cost model, uses one-hot
matrix products for segments, and keeps inverse diagonal blocks. The banded layout
above replaces the first two (one interval per block, no padding, no merge needed)
and already keeps inverse diagonal blocks. Not applied.

## GPU

Not tested; this machine has no GPU. On CPU, triangular solves are about 10x slower
than matrix-vector products of the same size, which is why the band solves use
explicit inverse diagonal blocks. The same layout (unrolled blocks, dense block
products) should map well to a GPU, where the batched block products dominate. The
unrolled band Cholesky compiles one kernel per block, so compile time grows with the
number of intervals (2.7 s for degree 5, 16 intervals on CPU).

## Memory for degree 5 (needed before any degree 5 solve)

Degree 5, 16 intervals, 2 Gauss points per interval ran out of memory (over 14 GB).
Two causes, both fixed in b4e914e:

- The factored Jacobian formed the (nodes, colors) products of all fields of a group
  at once. It now works on 128 colors at a time (`lax.map`): peak 8.5 GB+ -> 5.2 GB.
- The one-time check of the factored Jacobian against a plain JVP of the objective.
  LinearConstraintProjection runs the objective unjitted, and that JVP alone needed
  over 8 GB. The check now uses Richardson extrapolated central differences of the
  residual (step 1e-5 relative, agreement 3e-10, tolerance 1e-6).

Whole-solve peak is now about 8 GB for degree 5, 16 intervals.

## Grid near the axis (from the comparison thread's note, c42beb6)

The radial-cut grid gave surface rho `ceil(M * rho / cut)` poloidal modes, which
ignores the spline support width: near the axis it had far fewer poloidal points than
the modes present (comparison thread: iota off by up to 2.4% near the axis on NCSX).
`spline_grid_mres` now takes, per surface, the largest |m| with a kept radial function
that is nonzero there (9bf74c4). This adds nodes: degree 5, 16 intervals, 3 points per
interval goes to 22050 nodes. The same note found 2 points per interval too few for
degree 5, so the converged runs below use 3.

## Converged reference: Zernike L=24 (NCSX, stored surfaces, pressure 0 then full)

25 + 75 iterations, 2298 s (515 s + 1783 s), force error 1.74e-3 (stored solution
1.73e-3). Same script and protocol as the spline runs (`speedup/timed_solve.py`).

## Converged: degree 5, 16 intervals vs Zernike L=24 (NCSX)

Same protocol for both: stored NCSX surfaces as the initial guess, 25 iterations at
zero pressure, then 75 at full pressure. Force error on QuadratureGrid(2L_grid,
2M_grid, 2N_grid) of the stored L=24 solution.

| basis | stage 1 | stage 2 | total | force error |
|---|---|---|---|---|
| Zernike L=24 (tr qr) | 515 s, 25 its | 1783 s, 75 its | 2298 s | 1.736e-3 |
| spline degree 5, 16 intervals, 3 Gauss points per interval, cut 0.5 (banded) | 592 s, 25 its | 1650 s, 75 its | 2242 s | 1.738e-3 |

The spline matches the Zernike force error at about the same time (2.5 percent less).
10276 spline parameters against 22050 collocation nodes (44100 residuals). Stage 2
parts: Jacobian 654 s (76 calls, 8.6 s each), normal equations 377 s, Cholesky 282 s
(159 factorizations), CG 231 s. Stage 1 ran before 98f5ccf, stage 2 with it; stage 2
ran in its own process from the saved stage 1 result (running both stages in one
process keeps the first stage's objects alive through jit caches; the script now
clears them).

## Fewer iterations: 40 instead of 75 at full pressure

| basis | stage 1 (25 its) | stage 2 (40 its) | total | force error |
|---|---|---|---|---|
| Zernike L=24 | 448 s | 728 s | 1175 s | 1.747e-3 |
| spline degree 5, 16 intervals, 3 points per interval | 592 s | 900 s | 1492 s | 1.756e-3 |

Both bases lose under 1 percent of force error by stopping at 40 (Zernike 1.736e-3 ->
1.747e-3, spline 1.738e-3 -> 1.756e-3), so most of the second stage is spent on the
last percent. Timing noise on this machine is about 15 percent: the same Zernike
stage 1 took 515 s in the first run and 448 s here, and its stage 2 iterations took
23.8 s each in the first run against 18.2 s here. Within that noise the spline and
Zernike L=24 cost about the same per iteration and reach the same force error in the
same number of iterations.

## Fewer collocation nodes: 2 Gauss points per interval instead of 3

Degree 5, 16 intervals, with the new grid near the axis: 14700 nodes instead of 22050.

| points per interval | stage 1 (25 its) | stage 2 (40 its) | total | force error |
|---|---|---|---|---|
| 3 | 592 s | 900 s | 1492 s | 1.756e-3 |
| 2 | 436 s | 674 s | 1110 s | 1.33e-1 |

Each iteration is about 25 percent cheaper, but with 2 points the solve drives the
residual down on the nodes (final cost 5.5e-7) while the force error between them is
75 times worse. This agrees with the comparison thread's note (degree 5 with 2 points
fitted its own nodes to 9.7e-4 but was 0.18 between them). 3 points per interval is
the floor for degree 5; collocation cannot be cut this way.

## Jacobian per call (degree 5, 16 intervals, 3 points per interval)

The factored Jacobian is the largest part of each iteration (39 percent of stage 2).
Chunks of 64 colors instead of 128, and one segment sum per surface quantity instead
of one per field: 8.4 s -> 6.7 s per call (`speedup/jprof.py`). Larger chunks are
slower (256: 9.3 s, 512: 10.4 s). The rest of the cost is the elementwise products of
the radial, poloidal and toroidal factors over (nodes, colors) for every field: about
2e8 entries times nine fields per parameter. A further cut would need the products
shared between fields with the same poloidal and toroidal derivative orders. Not
done.
