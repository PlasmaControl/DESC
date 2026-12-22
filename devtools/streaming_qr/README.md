# Streaming-QR lsq-exact (prototype)

DESC's `lsq-exact` trust-region solve without storing the Jacobian. The residual's grid is cut into groups
of flux surfaces; each group's rows of [J | f] (J along the linear-constraint nullspace) are computed by
forward mode and folded into an (n+1) x (n+1) triangular factor with LAPACK's triangular-pentagonal QR
(`dtpqrt`). That factor gives the same R and Q^T f that `lsqtr`'s qr path uses, so `lsqtr_stream` runs DESC's
own trust-region step and radius update on it. Memory is about n^2 plus one group's rows.

- `streamqr.py`: `StreamQR` (factor build on any objective grid, group size from `budget_gb` or `per_group`,
  `check(y)` compares group rows with the full residual) and `lsqtr_stream`.
- `ex_compare.py`: dense `eq.solve(optimizer="lsq-exact")` vs streaming on a `desc.examples` case.
  Usage: `python ex_compare.py <example> {dense|stream} <maxiter> <jac_chunk_size> 0 <per_group | bX>`,
  e.g. `python ex_compare.py NCSX stream 10 200 0 b0.25` (0.25 GB group budget). Output goes to `$OUT`
  (default `results/examples`).
- `ex_summary_t.py`: table of dense vs streaming runs made with `TAG=_t`.
- `resolution_scan_plan.md`: plan for a GPU resolution scan of dense vs streaming on precise_QH and NCSX.
- `streamqr_gpu.py`: GPU version. Folds on the device (`fold="tp"`, blocked triangular-pentagonal QR), pads the groups to
  one shape so there is one compile, and has a trust-region step with less memory (`lsqtr_stream(..., tr_step="lean")`).
- `resscan.py`: runs one case of the scan, dense or streaming, and writes one JSON; `summarize.py` makes the tables and plots.
- `fold_test.py`, `fold_bench.py`: correctness and speed of the folds.

On all 14 `desc/examples` cases (own resolution, ConcentricGrid, `jac_chunk_size=200`, 10 steps) the
streaming solver took the same steps as dense on 13, at 0.88-1.05x the time and within 0.1 GB of its memory
(those Jacobians are 1-295 MB). On DSHAPE it matches `lsqtr` on the same projection but not `eq.solve`'s run.
On Arb4 at L=M=N=12 with QuadratureGrid it peaked at 3.4-3.8 GB against 9.8 GB for dense.
