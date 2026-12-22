# dense lsq-exact vs streaming-QR lsq-exact on a desc/examples case, own resolution and default grid
import sys, os, time, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desc.examples
from desc.objectives import ObjectiveFunction, ForceBalance, get_fixed_boundary_constraints, maybe_add_self_consistency
from desc.optimize import LinearConstraintProjection
from streamqr import StreamQR, lsqtr_stream, peak_rss_gb
name, method = sys.argv[1], sys.argv[2]
maxiter, chunk = int(sys.argv[3]), int(sys.argv[4])
compiled = sys.argv[5] == "1" if len(sys.argv) > 5 else False
pga = sys.argv[6] if len(sys.argv) > 6 else "3"
pg, budget = (3, float(pga[1:])) if pga.startswith("b") else (int(pga), None)
tag = os.environ.get("TAG", "")
outdir = os.environ.get("OUT", "results/examples")
os.makedirs(outdir, exist_ok=True)
out = f"{outdir}/{name}_{method}{tag}" + (f"_{pga}" if method != "dense" and pga != "3" else "")
eq = desc.examples.get(name)
eq.set_initial_guess()
t0 = time.time()
obj = ObjectiveFunction(ForceBalance(eq), jac_chunk_size=chunk)
cons = get_fixed_boundary_constraints(eq)
res = dict(name=name, method=method, chunk=chunk, L=eq.L, M=eq.M, N=eq.N, sym=bool(eq.sym))
if method == "dense":
    ts = time.time()
    eqs, info = eq.solve(objective=obj, constraints=cons, optimizer="lsq-exact", ftol=1e-8, xtol=1e-12, gtol=1e-12,
                         maxiter=maxiter, verbose=3, copy=True)
    res["t_solve"] = time.time() - ts
    lc = LinearConstraintProjection(ObjectiveFunction(ForceBalance(eqs), jac_chunk_size=chunk),
                                    ObjectiveFunction(maybe_add_self_consistency(eqs, get_fixed_boundary_constraints(eqs))))
    lc.build(verbose=0)
    y = np.asarray(lc.x(eqs)); res.update(nit=int(info["nit"]))
else:
    ts = time.time()  # includes building the projection, as eq.solve's time does
    lc = LinearConstraintProjection(obj, ObjectiveFunction(maybe_add_self_consistency(eq, cons))); lc.build(verbose=0)
    y0 = lc.x(eq)
    sq = StreamQR(lc, per_group=pg, chunk=chunk, compiled=compiled, budget_gb=budget)
    tb = time.time() - ts
    y, hist, tim = lsqtr_stream(lc, y0, sq, maxiter=maxiter, ftol=1e-8, xtol=1e-12, gtol=1e-12)
    res["t_solve"] = time.time() - ts
    res.update(groups=len(sq.groups), row_check=float(sq.check(y0)), n=int(sq.n), compiled=compiled, per_group=sq.per_group, budget_gb=budget)
    res.update(nit=len(hist) - 1, hist=[h["cost"] for h in hist], rows_s=tim.get("rows", 0), qr_s=tim.get("qr", 0))
    eqs = eq.copy()
    st = lc._objective.unpack_state(lc.recover(y))
    while isinstance(st, (list, tuple)):
        st = st[0]
    for k in ["R_lmn", "Z_lmn", "L_lmn", "Ra_n", "Za_n"]:
        setattr(eqs, k, np.asarray(st[k]))
f = np.asarray(lc.compute_scaled_error(y))
res.update(wall=time.time() - t0, cost=float(0.5 * f @ f), rss=peak_rss_gb(), n_red=int(lc._dim_x_reduced), dim_f=int(lc._objective.dim_f))
from desc.grid import QuadratureGrid
qg = QuadratureGrid(eqs.L_grid, eqs.M_grid, eqs.N_grid, eqs.NFP)
d = eqs.compute(["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol"], grid=qg)
res["F_norm"] = float(d["<|F|>_vol"] / d["<|grad(|B|^2)|/2mu0>_vol"])
np.save(out + "_y.npy", y)
print("RESULT", json.dumps(res), flush=True)
