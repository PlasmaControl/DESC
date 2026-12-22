# Plan: resolution scan, dense vs streaming-QR lsq-exact (precise_QH and NCSX, GPU)

## Goal

Find, for two equilibria, how solve time and peak memory grow with resolution for
DESC's dense `lsq-exact` and the streaming-QR `lsq-exact` (`StreamQR` / `lsqtr_stream`),
at the same `jac_chunk_size`. Locate the resolution where dense runs out of memory
(the stored Jacobian and its QR, which `jac_chunk_size` cannot shrink) and how far
streaming goes past it.

Hardware assumed: one GPU with at least 40 GB, CPU host with enough RAM to hold an
n x n factor in float64.

## 0. Setup

- Code: branch `dp/streaming-qr` on PlasmaControl/DESC (head 7cacce7, based on master
  7b27c66). Everything is in `devtools/streaming_qr/`: `streamqr.py` (`StreamQR`,
  `lsqtr_stream`), the runners `ex_compare.py` and `ex_summary_t.py` (output goes to `$OUT`),
  this plan and a README. Nothing else in DESC is changed on that branch.
- Environment for every run:
  - `JAX_ENABLE_X64=1`
  - `XLA_PYTHON_CLIENT_PREALLOCATE=false` (so peak memory is real use, not the pool)
  - Record `jax.devices()`, GPU model, driver/CUDA, DESC and JAX versions in each result file.
- One run per process, nothing else on the GPU (`nvidia-smi` check before each run).

### 0.1 Port the QR fold to the GPU (required before timing)

The current fold uses SciPy/LAPACK `dtpqrt` on the CPU. On a GPU that means copying each
group's rows to the host. Implement and compare, on one mid resolution (NCSX M=12):

1. **Host fold:** rows computed on GPU, copied to host, folded with `dtpqrt` (current code).
2. **Device fold:** `R, c = qr_r(vstack([[R, c], [G, g]]))` with `jnp.linalg.qr(mode="r")`
   on the GPU. Its cost per fold is O((n + p) n^2) for a group of p rows, so size groups
   with p >= n (budget-driven, see section 4); then the total is close to one dense QR.
3. Optional: a blocked triangular-pentagonal QR in JAX (Householder on the p x n block only),
   if 2 is much slower than 1.

Check each against dense QR of the same J: R matches up to column signs to 1e-12 relative,
c = Q^T f matches. Use the fastest that passes for the scan and say which in the results.

## 1. Cases and resolutions

Start each case from the stored example solution, raise resolution with
`eq.change_resolution(L, M, N)` (DESC's default L_grid, M_grid, N_grid), keep the boundary
and profiles, and keep the example's own grid type (both are sym=True, so the default
ConcentricGrid in ForceBalance). Same constraints as `eq.solve` builds.

| case | example file | ladder (L, M, N) |
|---|---|---|
| precise_QH | `desc/examples/precise_QH_output.h5` (8/8/8) | L=M=N = 6, 8, 10, 12, 14, 16, 18, 20, 22, 24 |
| NCSX | `desc/examples/NCSX_output.h5` (24/12/8) | (L, M, N) = (16,8,6), (20,10,7), (24,12,8), (28,14,10), (32,16,11), (36,18,12), (40,20,14) |

NCSX keeps its fringe ratio L = 2M and N about 2M/3. Extend either ladder upward until
streaming stops (section 5).

For every resolution, log: number of reduced unknowns n, residual rows m, grid nodes,
and the predicted sizes 8 m n (dense J) and 8 n^2 (streaming R).

## 2. Solve settings (same for both solvers)

- `ForceBalance(eq, grid=default)`, `ObjectiveFunction(..., jac_chunk_size=C)`.
- Main scan: C = 200. If C = 200 runs out of memory on the Jacobian build itself (not the QR)
  at some resolution, also run C = 50 at that resolution for both solvers.
- `optimizer="lsq-exact"` for dense; `lsqtr_stream` for streaming; ftol 1e-8, xtol and
  gtol 1e-12; 10 steps fixed (`maxiter=10`), so both do the same work.
- Streaming group size: from a memory budget (`budget_gb`), default 2 GB on the GPU
  (section 4 sweeps it).

## 3. Measurements per run

- **Peak GPU memory:** `jax.devices()[0].memory_stats()["peak_bytes_in_use"]` after the solve;
  also sample `nvidia-smi --query-gpu=memory.used` every 0.5 s in a side process.
- **Peak host RSS** (the host fold keeps R on the host).
- **Time:** total, compile (first step), and mean time per step for steps 2-10. Split per
  step into Jacobian/rows, QR or folds, and the trust-region subproblem (`block_until_ready`
  around each part).
- **Result check:** cost at every step, final cost, max relative difference of final state
  vector and of R_lmn/Z_lmn/L_lmn vs dense. Pass if per-step costs agree to 1e-6 relative
  and final states to 1e-8.
- **Failure:** record OOM (where: Jacobian build, QR, or elsewhere), and the traceback.
- Write one JSON per run (`results/resscan/<case>_<L>_<M>_<N>_<solver>_c<C>.json`) and
  the log.

## 4. Knob sweeps (at two resolutions per case: the largest where dense fits, and the
first where it doesn't)

- **Streaming group size:** `budget_gb` = 0.25, 0.5, 1, 2, 4, 8. Expect memory to rise
  about linearly with the budget, and time to drop until each group has p >= n rows,
  then flatten. Pad groups to one shape so there is one compile, and report compile time
  separately.
- **jac_chunk_size:** C = 50, 200, 500 for both solvers. Expect dense peak memory to stay
  near its J + QR floor at every C, and C to change mainly time and the Jacobian
  build's transient memory.

## 5. Stopping rules

- Dense: stop the ladder at the first OOM; also run one rung past it to confirm.
- Streaming: continue until any of: OOM, R (8 n^2) over half the GPU memory, compile time
  over 20 min, or time per step over 30 min.

## 6. Deliverables

- Table per case: resolution, n, m, dense and streaming time per step, compile time,
  peak GPU memory, pass/fail, OOM location.
- Plots (log-log): peak memory vs n with the 8 m n and 8 n^2 lines; time per step vs n;
  streaming/dense time ratio vs n.
- The resolution where dense first runs out of memory, and the highest resolution
  streaming reaches.
- Knob sweep tables (group budget, jac_chunk_size).
- A short note on what the GPU fold choice (0.1) cost.

Commit new code and results on a branch made from `dp/streaming-qr`; no PR.
