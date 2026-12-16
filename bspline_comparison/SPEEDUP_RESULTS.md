# B-spline speed-up results (branch `bspline-speedup`)

Machine: 4 cores, 15 GB, no GPU, Python 3.13, jax 0.12. NCSX, stored L=24 M=12 N=8.
Spline case unless stated: degree 3, 16 intervals, 2 Gauss points per interval,
`axis_power="full"`, `radial_cut=0.5` (3179 modes, 11825 nodes, dim_x 9078, dim_f 23650).
Zernike L=24 baseline (L_grid 36): 4750 nodes, dim_x 3878, Jacobian 10.3 s here
(3878 JVPs, 2.6 ms each), 27.6 s per iteration in the handoff.
Scripts: `bspline_comparison/speedup/`.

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
