"""HELIOTRON from DESC's default initial guess, directly or with continuation.

Usage:
    python heliotron.py LABEL basis=zernike|bspline mode=direct|cont key=value ...

Keys: M, N [reference values; lower them only for quick tests], L [24 for Zernike, intervals for splines], L_grid [36] (Zernike), degree [5],
nq [3] Gauss points per interval, axis_power [full], cut [0] (radial_cut),
tr [qr or banded], maxiter [300 direct, 100 per continuation step],
pres_step [0.5], bdry_step [0.25], mres_step [6] (Zernike continuation only),
shaping [perturb or blend] and pert_order [2] (spline continuation), resume_from, resume_stage [vacuum, pressure, or shape: the last
checkpoint of the blended shaping], prior_s,
prior_nit (spline continuation restarted from a saved stage; vacuum_s and vacuum_nit are
older names for prior_s and prior_nit).

Zernike continuation is DESC's solve_continuation_automatic (vacuum tokamak with
poloidal resolution steps, then pressure, then 3D shaping). B-spline equilibria cannot
change resolution, so the spline continuation keeps full resolution and does the same
vacuum tokamak solve in one step, then the same pressure and shaping steps
(``_add_pressure`` and ``_add_shaping``, perturbation plus solve). The final
equilibrium is saved to eq_HELIOTRON_LABEL.h5, timing to heliotron_runs.json; run
``experiments.py HELIOTRON --diagnose LABEL eq_HELIOTRON_LABEL.h5`` for the
comparison against the stored L=24 solution.
"""

import functools
import json
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

import desc.examples  # noqa: E402
import desc.io  # noqa: E402
from desc.continuation import (  # noqa: E402
    _add_pressure,
    _add_shaping,
    solve_continuation_automatic,
)
from desc.equilibrium import EquilibriaFamily, Equilibrium  # noqa: E402
from desc.grid import LinearGrid, QuadratureGrid  # noqa: E402

label = sys.argv[1]
opts = dict(a.split("=") for a in sys.argv[2:])
basis = opts.get("basis", "zernike")
mode = opts.get("mode", "direct")
tr = opts.get("tr", "qr")
tol = dict(ftol=1e-8, xtol=1e-12, gtol=1e-12)
ref = desc.examples.get("HELIOTRON")

common = dict(
    Psi=ref.Psi,
    NFP=ref.NFP,
    sym=ref.sym,
    M=int(opts.get("M", ref.M)),
    N=int(opts.get("N", ref.N)),
    M_grid=2 * int(opts.get("M", ref.M_grid // 2)),
    N_grid=2 * int(opts.get("N", ref.N_grid // 2)),
    surface=ref.surface.copy(),
    pressure=ref.pressure.copy(),
    iota=ref.iota.copy(),
)
if "M" in opts or "N" in opts:  # low-resolution test runs
    common["surface"].change_resolution(M=common["M"], N=common["N"])
if basis == "zernike":
    eq = Equilibrium(
        L=int(opts.get("L", ref.L)),
        L_grid=int(opts.get("L_grid", ref.L_grid)),
        spectral_indexing=ref.spectral_indexing,
        **common,
    )
else:
    Ls = int(opts["L"])
    eq = Equilibrium(
        L=Ls,
        L_grid=int(opts.get("nq", 3)) * Ls,
        radial_basis="bspline",
        spline_degree=int(opts.get("degree", 5)),
        spline_axis_power=opts.get("axis_power", "full"),
        spline_radial_cut=float(opts.get("cut", 0)),
        **common,
    )

# every solve (also inside the continuation helpers) uses the chosen trust region
# method, and the iterations of all solves are counted
_solve = Equilibrium.solve
nits = []


@functools.wraps(_solve)
def solve(self, *args, **kwargs):
    kwargs.setdefault("options", {}).setdefault("tr_method", tr)
    out = _solve(self, *args, **kwargs)
    nits.append(int(out[1]["nit"]))
    return out


Equilibrium.solve = solve

def shape_by_blending(eq_full, fam, step, maxiter, ratio=0.0):
    """Add the non-axisymmetric boundary in steps, blending each change inward."""
    prev = fam[-1]
    full = eq_full.surface
    axisym = np.where(full.R_basis.modes[:, 2] == 0, 1.0, 0.0)
    axisymZ = np.where(full.Z_basis.modes[:, 2] == 0, 1.0, 0.0)
    igrid = LinearGrid(rho=np.linspace(0, 1, 6 * prev.L + 12)[1:], M=2 * prev.M,
                       N=2 * prev.N, NFP=prev.NFP)
    rho = igrid.nodes[:, 0]
    AR = full.R_basis.evaluate(igrid.nodes)
    AZ = full.Z_basis.evaluate(igrid.nodes)
    wR = rho[:, None] ** np.abs(full.R_basis.modes[None, :, 1])
    wZ = rho[:, None] ** np.abs(full.Z_basis.modes[None, :, 1])
    while ratio < 1 - 1e-12:
        new_ratio = min(1.0, ratio + step)
        dR = (new_ratio - ratio) * full.R_lmn * (1 - axisym)
        dZ = (new_ratio - ratio) * full.Z_lmn * (1 - axisymZ)
        d = prev.compute(["R", "Z", "lambda"], grid=igrid)
        eqk = prev.copy()
        surf = prev.surface.copy()
        surf.R_lmn = full.R_lmn * (axisym + new_ratio * (1 - axisym))
        surf.Z_lmn = full.Z_lmn * (axisymZ + new_ratio * (1 - axisymZ))
        eqk.surface = surf
        eqk.set_initial_guess(igrid, d["R"] + (np.asarray(AR) * wR) @ dR,
                              d["Z"] + (np.asarray(AZ) * wZ) @ dZ, d["lambda"])
        eqk.axis = eqk.get_axis()
        print(f"shaping step to boundary ratio {new_ratio}: nested {eqk.is_nested()}", flush=True)
        eqk.solve(maxiter=maxiter, verbose=1, **tol)
        fam.append(eqk)
        prev, ratio = eqk, new_ratio
        # checkpoint, so a restart can go on from here (resume_stage=shape)
        eqk.save(f"eq_HELIOTRON_{label}_shape.h5")
        json.dump(dict(ratio=ratio, elapsed_s=time.time() - t0, nits=nits),
                  open(f"heliotron_{label}_checkpoint.json", "w"))
    return fam


t0 = time.time()
steps = 1
if mode == "direct":
    eq.solve(maxiter=int(opts.get("maxiter", 300)), verbose=2, **tol)
    final = eq
elif basis == "zernike":
    fam = solve_continuation_automatic(
        eq,
        maxiter=int(opts.get("maxiter", 100)),
        verbose=1,
        mres_step=int(opts.get("mres_step", 6)),
        pres_step=float(opts.get("pres_step", 0.5)),
        bdry_step=float(opts.get("bdry_step", 0.25)),
        **tol,
    )
    final, steps = fam[-1], len(fam)
else:
    # vacuum tokamak at full resolution: axisymmetric part of the boundary, no pressure
    eq0 = eq.copy()
    surf = eq.surface.copy()
    surf.R_lmn = np.where(surf.R_basis.modes[:, 2] == 0, surf.R_lmn, 0)
    surf.Z_lmn = np.where(surf.Z_basis.modes[:, 2] == 0, surf.Z_lmn, 0)
    eq0.surface = surf
    pres = eq.pressure.copy()
    pres.params = pres.params * 0
    eq0.pressure = pres
    eq0.set_initial_guess()
    maxiter = int(opts.get("maxiter", 100))
    stage = opts.get("resume_stage", "vacuum")
    start_ratio = 0.0
    if stage == "shape":
        # restart from the last shaping checkpoint, with its time and iterations
        ck = json.load(open(f"heliotron_{label}_checkpoint.json"))
        eq0 = desc.io.load(f"eq_HELIOTRON_{label}_shape.h5")
        t0 -= ck["elapsed_s"]
        nits.extend(ck["nits"])
        start_ratio = ck["ratio"]
    elif "resume_from" in opts:
        # restart from a saved stage (resume_stage: vacuum, the default, or pressure);
        # the time and iterations already spent (vacuum_s or prior_s, and vacuum_nit or
        # prior_nit, a comma-separated list per solve) are added to the totals
        eq0 = desc.io.load(opts["resume_from"])
        t0 -= float(opts.get("prior_s", opts.get("vacuum_s", 0)))
        nits.extend(int(n) for n in str(opts.get("prior_nit", opts.get("vacuum_nit", ""))).split(",") if n)
    else:
        eq0.solve(maxiter=maxiter, verbose=1, **tol)
        eq0.save(f"eq_HELIOTRON_{label}_vacuum.h5")
    fam = EquilibriaFamily(eq0)
    kw = dict(objective="force", optimizer="lsq-exact", pert_order=int(opts.get("pert_order", 2)),
              maxiter=maxiter, verbose=1, **tol)
    if stage == "vacuum":
        fam = _add_pressure(eq, fam, float(opts.get("pres_step", 0.5)), **kw)
        fam[-1].save(f"eq_HELIOTRON_{label}_pressure.h5")
    if opts.get("shaping", "perturb") == "blend":
        # 3D shaping without DESC's perturbation step (which does not fit in memory at
        # this size, and without which the boundary steps leave crossed surfaces): each
        # step moves the boundary by bdry_step of its non-axisymmetric part and carries
        # the change into the interior as rho^|m| times the boundary change of each
        # (m, n) mode, fitted to the basis, before solving.
        fam = shape_by_blending(eq, fam, float(opts.get("bdry_step", 0.25)), maxiter,
                                ratio=start_ratio)
    else:
        fam = _add_shaping(eq, fam, float(opts.get("bdry_step", 0.25)), **kw)
    final = fam[-1]
    # one step per solve, also those done before a restart
    steps = len(nits)
t = time.time() - t0

final.save(f"eq_HELIOTRON_{label}.h5")  # save before anything else can fail
qgrid = QuadratureGrid(2 * ref.L_grid, 2 * ref.M_grid, 2 * ref.N_grid, ref.NFP)
d = final.compute(["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol"], grid=qgrid)
row = dict(
    label=label,
    basis=basis,
    mode=mode,
    L=int(final.L),
    modes=int(final.R_basis.num_modes),
    F_norm=float(d["<|F|>_vol"] / d["<|grad(|B|^2)|/2mu0>_vol"]),
    total_time_s=t,
    iterations=int(sum(nits)),
    solves=len(nits),
    steps=steps,
    nested=bool(final.is_nested()),
    opts={k: v for k, v in opts.items() if k not in ("basis", "mode")},
)
path = "heliotron_runs.json"
rows = json.load(open(path)) if os.path.exists(path) else []
rows = [r for r in rows if r["label"] != label] + [row]
json.dump(rows, open(path, "w"), indent=1)
print(json.dumps(row), flush=True)
