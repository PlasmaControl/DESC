"""Solve a DESC example from the default initial guess with/without an angle condition.

usage: python run_solve.py NAME VARIANT WEIGHT [L M N] [--maxiter K] [--pres FRAC]
VARIANT in {none, star, cond}
"""
import argparse, json, os, time, warnings

warnings.filterwarnings("ignore")
import numpy as np

import desc.optimize._desc_wrappers as dw
from desc.equilibrium import Equilibrium
from desc.examples import get
from desc.objectives import (
    ForceBalance,
    ObjectiveFunction,
    SpectralCondensation,
    StarLikeAngle,
    get_fixed_boundary_constraints,
)

def henn_fun(params):
    return HC @ (jnp.concatenate([params["R_lmn"], params["Z_lmn"]]) - HX0)


ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("variant")
ap.add_argument("weight", type=float)
ap.add_argument("res", nargs="*", type=int)
ap.add_argument("--maxiter", type=int, default=100)
ap.add_argument("--ftol", type=float, default=0)
ap.add_argument("--xtol", type=float, default=0)
ap.add_argument("--gtol", type=float, default=0)
ap.add_argument("--tag", default="")
ap.add_argument("--exactb", action="store_true")  # project boundary to exact Henneberg form at eq resolution
ap.add_argument("--chunk", type=int, default=0)  # jac_chunk_size, to save memory
ap.add_argument("--reparam", default="")  # "af,s": Henneberg-reparametrize the boundary
ap.add_argument("--henn", default="1,-1")  # alpha_fac,handedness for henn variants
a = ap.parse_args()

ref = get(a.name)
L, M, N = a.res if a.res else (ref.L, ref.M, ref.N)
kw = dict(pressure=ref.pressure)
if ref.pressure is None:  # kinetic profiles (e.g. reactor_QA)
    for k_ in ("electron_density", "electron_temperature", "ion_temperature", "atomic_number"):
        kw[k_] = getattr(ref, k_)
if ref.iota is not None:
    kw["iota"] = ref.iota
else:
    kw["current"] = ref.current
surface = ref.surface
if a.reparam:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from henneberg import reparam_boundary
    af, sh = map(int, a.reparam.split(","))
    surface, _ = reparam_boundary(surface, af, sh, M=surface.M + 8, N=surface.N + 4)
    if a.exactb:
        from henneberg import project_boundary_exact
        surface = surface.copy()
        surface.change_resolution(M=M, N=N)
        surface = project_boundary_exact(surface, af, sh)
eq = Equilibrium(
    surface=surface, Psi=ref.Psi, NFP=ref.NFP, L=L, M=M, N=N,
    L_grid=2 * L, M_grid=2 * M, N_grid=2 * N, sym=ref.sym, **kw,
)
fb = ForceBalance(eq)
objs = [fb]
if a.variant == "star":
    objs.append(StarLikeAngle(eq, weight=a.weight))
elif a.variant == "cond":
    objs.append(SpectralCondensation(eq, weight=a.weight))
objective = ObjectiveFunction(tuple(objs), deriv_mode="batched", jac_chunk_size=a.chunk or "auto")
constraints = get_fixed_boundary_constraints(eq)
if a.variant.startswith("lam"):
    from desc.objectives import FixModeLambda
    k = int(a.variant[3:])
    md = eq.L_basis.modes
    sel = (md[:, 0] > np.abs(md[:, 1]) + 2 * k) & ~((md[:, 1] == 0) & (md[:, 2] == 0))
    constraints = constraints + (FixModeLambda(eq, modes=md[sel]),)
    print("lambda gauge: fixing", sel.sum(), "of", len(md), "lambda modes")

if a.variant.startswith("henn"):
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import jax.numpy as jnp
    from henneberg import henneberg_rows, gauge_dirs, transversal_rows
    from desc.objectives import LinearObjectiveFromUser
    af, sh = map(int, a.henn.split(","))
    if a.variant == "henn":  # library constraint
        from desc.objectives import HennebergAngle
        hobj = HennebergAngle(eq, alpha_fac=af, handedness=sh)
        constraints = constraints + (hobj,)
    if a.variant != "henn":
        C, info = henneberg_rows(eq, af, sh)
    else:
        C, info = np.zeros((1, 1)), dict(rank=hobj.dim_f if hasattr(hobj, "_dim_f") else -1)
    if a.variant == "hennT":
        C, k = transversal_rows(C, gauge_dirs(eq))
    print("henneberg rows", C.shape, info["rank"], flush=True)
    HC = jnp.asarray(C)
    # target C x = 0: interior is exactly Henneberg (rows are orthogonal to the boundary rows, so this
    # is consistent with any boundary); earlier version used C (x - x_initial) = 0, which kept the
    # initial guess's non-Henneberg angle.
    HX0 = jnp.zeros(eq.R_lmn.size + eq.Z_lmn.size)
    if a.variant != "henn":
        constraints = constraints + (LinearObjectiveFromUser(henn_fun, eq, name="henneberg angle"),)

hist = []
orig = dw.lsqtr


def patched(fun, x0, jac, *args, callback=None, **kw):
    t0 = T0[0]
    nF = fb.dim_f

    def cb(x, *cargs):
        f = np.asarray(fun(x, *cargs))
        hist.append((time.time() - t0, float(np.sum(f[:nF] ** 2) / 2), float(np.sum(f[nF:] ** 2) / 2)))
        print(f"it {len(hist)} t {hist[-1][0]:.1f} cost {hist[-1][1]:.3e}", flush=True)
        return False

    f0 = np.asarray(fun(x0, *args[:0])) if False else None
    return orig(fun, x0, jac, *args, callback=cb, **kw)


dw.lsqtr = patched
t = time.time()
T0 = [t]
if a.variant.startswith("frz"):
    from desc.objectives import FixModeLambda
    k, n1 = map(int, a.variant[3:].split("x"))
    eq.solve(objective=objective, constraints=constraints, optimizer="lsq-exact",
             ftol=a.ftol, xtol=a.xtol, gtol=a.gtol, maxiter=n1, verbose=0, copy=False)
    md = eq.L_basis.modes
    sel = (md[:, 0] > np.abs(md[:, 1]) + 2 * k) & ~((md[:, 1] == 0) & (md[:, 2] == 0))
    constraints = constraints + (FixModeLambda(eq, modes=md[sel]),)  # target = current values
    print("freeze lambda gauge after", n1, "its: fixing", sel.sum(), "modes", flush=True)
    a.maxiter -= n1
    fb = ForceBalance(eq)
    objective = ObjectiveFunction((fb,))
eq, res = eq.solve(
    objective=objective, constraints=constraints, optimizer="lsq-exact",
    ftol=a.ftol, xtol=a.xtol, gtol=a.gtol, maxiter=a.maxiter, verbose=0, copy=False,
)
wall = time.time() - t

# physical diagnostics (gauge invariant)
from desc.grid import LinearGrid, QuadratureGrid
_fn = f"/root/work/out/{a.name}_{a.variant}_{a.weight:g}_{L}_{M}_{N}{a.tag}.json"
eq.save(_fn.replace(".json", ".h5"))  # save first, in case diagnostics fail
print("force cost per iter:", " ".join("%.2e" % h[1] for h in hist), flush=True)

qg = QuadratureGrid(L=2 * L, M=2 * M, N=2 * N, NFP=eq.NFP)
d = eq.compute(["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol", "<beta>_vol", "W"], grid=qg)
fnorm = float(d["<|F|>_vol"] / d["<|grad(|B|^2)|/2mu0>_vol"])
fb2 = ObjectiveFunction(ForceBalance(eq)); fb2.build(verbose=0)
fcost = float(np.sum(np.asarray(fb2.compute_scaled_error(fb2.x(eq))) ** 2) / 2)
rg = LinearGrid(rho=np.linspace(0.05, 1, 20), NFP=eq.NFP, axis=False)
iota = np.asarray(eq.compute("iota", grid=rg)["iota"])
iota = iota[rg.unique_rho_idx]
# flux-surface cross-sections at a few rho and zeta (for gauge-invariant comparison)
curves = {}
for rho in [0.25, 0.5, 0.75]:
    for zi, ze in enumerate([0, np.pi / eq.NFP]):
        g = LinearGrid(rho=rho, theta=np.linspace(0, 2 * np.pi, 400, endpoint=False), zeta=ze, NFP=eq.NFP)
        dd = eq.compute(["R", "Z"], grid=g)
        curves[f"{rho}_{zi}"] = np.stack([dd["R"], dd["Z"]]).tolist()
ax = eq.axis
out = dict(
    name=a.name, variant=a.variant, weight=a.weight, L=L, M=M, N=N, wall=wall,
    nfev=int(res["nfev"]), njev=int(res["njev"]), nit=int(res["nit"]), message=str(res["message"]),
    fnorm=fnorm, force_cost=fcost, beta=float(d["<beta>_vol"]), W=float(d["W"]),
    iota=iota.tolist(), axis_R=np.asarray(ax.R_n).tolist(), axis_Z=np.asarray(ax.Z_n).tolist(),
    hist=hist, curves=curves,
)
fn = f"/root/work/out/{a.name}_{a.variant}_{a.weight:g}_{L}_{M}_{N}{a.tag}.json"
json.dump(out, open(fn, "w"))
eq.save(fn.replace(".json", ".h5"))
print(json.dumps({k: v for k, v in out.items() if k not in ("hist", "curves", "iota", "axis_R", "axis_Z")}))
print("force cost per iter:", " ".join("%.2e" % h[1] for h in hist))
