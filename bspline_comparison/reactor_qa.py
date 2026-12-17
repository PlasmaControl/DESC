"""Reactor QA with a self-consistent Redl bootstrap current, Zernike vs B-spline radial basis.

Usage:
    python reactor_qa.py LABEL basis=zernike L=24 [K=24] [maxiter=40] [ftol=1e-8]
    python reactor_qa.py LABEL basis=bspline L=16 degree=5 nq=3 cut=0.5 [knots=edge:0.5|ends:0.5]

Every run starts from the same guess: the stored reactor_QA solution (Zernike L=8) and its
current profile, fitted into the basis being tested. M=8, N=8 (M_grid=N_grid=16) as stored.
The current is a PowerSeriesProfile in rho of degree K (c_0=c_1=0), the same K for every
run, so only the equilibrium's radial basis changes between runs.

Self-consistency follows DESC's bootstrap tutorial (Picard iteration): solve force balance,
compute "current Redl" (helicity (1,0)) on a fixed grid, refit the current, re-solve, until
the current changes by less than `pictol` (relative, max over rho) or `npic` updates.
The first solve and the solve after the last update get `maxiter` iterations, the solves
in between `picmaxiter`.

Writes eq_RQA_<LABEL>.h5 and appends one JSON row to reactor_qa_runs.json: wall time
(including JIT compile and set-up), solve time, iterations, Picard steps, peak memory.
"""

import json
import os
import resource
import sys
import time
import warnings

if "warn=1" not in sys.argv:
    warnings.filterwarnings("ignore")
import numpy as np

T_START = time.time()
import jax  # noqa: E402

import desc.examples  # noqa: E402
from desc.equilibrium import Equilibrium  # noqa: E402
from desc.grid import LinearGrid, QuadratureGrid  # noqa: E402
from desc.objectives import ForceBalance, ObjectiveFunction  # noqa: E402
from desc.profiles import PowerSeriesProfile  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
label = sys.argv[1]
opts = dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a)
basis = opts.get("basis", "zernike")
Ls = int(opts["L"])
K = int(opts.get("K", 24))
maxiter = int(opts.get("maxiter", 40))
ftol = float(opts.get("ftol", 1e-8))
npic = int(opts.get("npic", 6))
picmaxiter = int(opts.get("picmaxiter", 15))
pictol = float(opts.get("pictol", 1e-3))
outdir = opts.get("outdir", os.path.join(HERE, "rqa_eqs"))
os.makedirs(outdir, exist_ok=True)

ref = desc.examples.get("reactor_QA")
M, N = ref.M, ref.N
c0 = np.zeros(K + 1)
c0[: ref.current.params.size] = np.asarray(ref.current.params)
current = PowerSeriesProfile(c0, np.arange(K + 1), sym=False)
common = dict(
    M=M, N=N, M_grid=ref.M_grid, N_grid=ref.N_grid, Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym,
    surface=ref.surface.copy(), current=current,
    electron_density=ref.electron_density.copy(),
    electron_temperature=ref.electron_temperature.copy(),
    ion_temperature=ref.ion_temperature.copy(),
    atomic_number=ref.atomic_number.copy(),
    ensure_nested=False,
)
if basis == "zernike":
    eq = Equilibrium(L=Ls, L_grid=int(opts.get("L_grid", 2 * Ls)),
                     spectral_indexing=ref.spectral_indexing, **common)
    tr = "qr"
else:
    p = int(opts.get("degree", 5))
    nq = int(opts.get("nq", 3))
    knots = None
    kspec = opts.get("knots", "uniform")
    if kspec.startswith("edge"):
        # graded knots: spacing shrinks linearly toward the edge, edge/axis ratio g
        g = float(kspec.split(":")[1])
        w = np.linspace(1, g, Ls)
    elif kspec.startswith("ends"):
        # graded knots: spacing shrinks linearly toward both axis and edge, end/middle ratio g
        g = float(kspec.split(":")[1])
        w = 1 - (1 - g) * np.abs(np.linspace(-1, 1, Ls))
    if kspec.startswith(("edge", "ends")):
        knots = np.concatenate([[0], np.cumsum(w) / w.sum()])
        knots[-1] = 1.0
    eq = Equilibrium(L=Ls, L_grid=nq * Ls, radial_basis="bspline", spline_degree=p,
                     spline_knots=knots, spline_axis_power="full",
                     spline_radial_cut=float(opts.get("cut", 0.5)), **common)
    tr = "banded"

# same initial geometry for every run: the stored L=8 solution
igrid = LinearGrid(rho=np.linspace(0, 1, 6 * max(Ls, 8) + 12)[1:], M=2 * M, N=2 * N,
                   NFP=ref.NFP)
zd = ref.compute(["R", "Z", "lambda"], grid=igrid)
eq.set_initial_guess(igrid, zd["R"], zd["Z"], zd["lambda"])
eq.axis = eq.get_axis()

# fixed grid for the bootstrap current, the same for every run
nb = 48
bgrid = LinearGrid(M=ref.M_grid, N=ref.N_grid, NFP=ref.NFP, sym=ref.sym,
                   rho=np.linspace(1 / nb, 1, nb) - 1 / (2 * nb))
# fit the current with as many terms as the profile holds (Equilibrium raises a power
# series profile to the basis L when L > K, so Zernike L=32 gets K=32)
K = int(np.asarray(eq.c_l).size - 1)
XX = np.fliplr(np.vander(bgrid.compress(bgrid.nodes[:, 0]), K + 1)[:, :-2])


def solve(maxiter=maxiter):
    obj = ObjectiveFunction(ForceBalance(eq), jac_chunk_size=600)
    obj.build(verbose=0)
    t0 = time.time()
    _, res = eq.solve(objective=obj, ftol=ftol, xtol=1e-12, gtol=1e-12, maxiter=maxiter,
                      verbose=int(opts.get("verbose", 1)), options={"tr_method": tr})
    return time.time() - t0, int(res["nit"]), float(res["cost"])


# checkpoint after every solve, so a killed run can resume (resume=1); times add up
ckpt = os.path.join(outdir, f"ckpt_RQA_{label}")
t_solve, nit, hist, wall_prev, rss_prev, k0 = 0.0, 0, [], 0.0, 0.0, 1
if opts.get("resume") == "1" and os.path.exists(ckpt + ".json"):
    st = json.load(open(ckpt + ".json"))
    import desc.io

    e0 = desc.io.load(ckpt + ".h5")
    eq.R_lmn, eq.Z_lmn, eq.L_lmn, eq.c_l = e0.R_lmn, e0.Z_lmn, e0.L_lmn, e0.c_l
    t_solve, nit, hist = st["t_solve"], st["nit"], st["hist"]
    wall_prev, rss_prev, k0 = st["wall"], st["rss"], st["next_step"]
    print("resumed at step", k0, flush=True)
T_RUN = time.time()


def checkpoint(next_step):
    eq.save(ckpt + ".h5")
    json.dump(dict(t_solve=t_solve, nit=nit, hist=hist, next_step=next_step,
                   wall=wall_prev + time.time() - (T_START if wall_prev == 0 else T_RUN),
                   rss=max(rss_prev, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                           / 1e6)), open(ckpt + ".json", "w"))


if k0 == 1 and not hist:
    dt, it, cost = solve()
    t_solve += dt
    nit += it
    hist.append(dict(step=0, time=dt, nit=it, cost=cost))
    print(json.dumps(hist[-1]), flush=True)
    checkpoint(1)
for k in range(k0, npic + 1):
    if hist and hist[-1].get("last"):
        break
    d = eq.compute("current Redl", grid=bgrid, helicity=(1, 0))
    cur = bgrid.compress(d["current Redl"])
    new = np.pad(np.linalg.lstsq(XX, cur, rcond=None)[0], (2, 0))
    old_vals = XX @ np.asarray(eq.c_l)[2:]
    change = float(np.max(np.abs(XX @ new[2:] - old_vals)) / np.max(np.abs(XX @ new[2:])))
    eq.c_l = new
    last = change < pictol or k == npic
    dt, it, cost = solve(maxiter if last else picmaxiter)
    t_solve += dt
    nit += it
    hist.append(dict(step=k, change=change, time=dt, nit=it, cost=cost, last=last))
    print(json.dumps(hist[-1]), flush=True)
    checkpoint(k + 1)
    if last:
        break

fname = os.path.join(outdir, f"eq_RQA_{label}.h5")
eq.save(fname)
qg = QuadratureGrid(2 * ref.L_grid + 8, 2 * ref.M_grid, 2 * ref.N_grid, ref.NFP)
dq = eq.compute(["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol"], grid=qg)
row = dict(label=label, opts=opts, K=K, dim_x=int(eq.R_basis.num_modes + eq.Z_basis.num_modes
           + eq.L_basis.num_modes), wall=wall_prev + time.time() - (T_START if wall_prev == 0 else T_RUN),
           resumed=wall_prev > 0, solve=t_solve, nit=nit,
           picard=len(hist) - 1, picard_change=hist[-1].get("change"),
           F_norm=float(dq["<|F|>_vol"] / dq["<|grad(|B|^2)|/2mu0>_vol"]),
           peak_rss_GB=max(rss_prev, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6),
           file=os.path.relpath(fname, HERE), history=hist)
print(json.dumps(row), flush=True)
with open(os.path.join(HERE, "reactor_qa_runs.json"), "a") as f:
    f.write(json.dumps(row) + "\n")
