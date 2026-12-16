"""Per-iteration cost of a spline solve on a stock example (probe, few iterations).

Usage: python probe_cost.py NAME degree intervals nq tr [axis_power] [cut] [iters]
(degree 0 means Zernike with L=intervals, L_grid=nq)
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import desc.examples
from desc.equilibrium import Equilibrium
from desc.objectives import ForceBalance, ObjectiveFunction

name, p, Ls, nq, tr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
ap = sys.argv[6] if len(sys.argv) > 6 else "full"
cut = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
nit = int(sys.argv[8]) if len(sys.argv) > 8 else 2
ap = ap if ap == "full" else int(ap)
ref = desc.examples.get(name)
kw = dict(Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid,
          N_grid=ref.N_grid, surface=ref.surface.copy(), pressure=ref.pressure,
          iota=ref.iota, current=ref.current, ensure_nested=False)
if p == 0:
    eq = Equilibrium(L=Ls, L_grid=nq, spectral_indexing=ref.spectral_indexing, **kw)
else:
    eq = Equilibrium(L=Ls, L_grid=nq * Ls, radial_basis="bspline", spline_degree=p,
                     spline_axis_power=ap, spline_radial_cut=cut, **kw)
obj = ObjectiveFunction(ForceBalance(eq), jac_chunk_size=600)
obj.build(verbose=0)
nodes = obj.objectives[0]._constants["transforms"]["grid"].num_nodes
eq.solve(objective=obj, maxiter=1, verbose=0, options={"tr_method": tr}, copy=True)
t0 = time.time()
_, res = eq.solve(objective=obj, ftol=0, xtol=0, gtol=0, maxiter=nit, verbose=0,
                  options={"tr_method": tr}, copy=True)
t = time.time() - t0
print(json.dumps(dict(name=name, cut=cut, degree=p, L=Ls, nq=nq, tr=tr, modes=int(eq.R_basis.num_modes),
                      nodes=int(nodes), nit=int(res["nit"]), s_per_it=t / max(int(res["nit"]), 1))), flush=True)
