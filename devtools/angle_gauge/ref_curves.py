import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from desc.examples import get
from desc.grid import LinearGrid, QuadratureGrid
name = sys.argv[1]
eq = get(name)
curves = {}
for rho in [0.25, 0.5, 0.75]:
    for zi, ze in enumerate([0, np.pi / eq.NFP]):
        g = LinearGrid(rho=rho, theta=np.linspace(0, 2 * np.pi, 400, endpoint=False), zeta=ze, NFP=eq.NFP)
        dd = eq.compute(["R", "Z"], grid=g)
        curves[f"{rho}_{zi}"] = np.stack([dd["R"], dd["Z"]]).tolist()
qg = QuadratureGrid(L=2 * eq.L, M=2 * eq.M, N=2 * eq.N, NFP=eq.NFP)
d = eq.compute(["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol", "<beta>_vol", "W"], grid=qg)
rg = LinearGrid(rho=np.linspace(0.05, 1, 20), NFP=eq.NFP, axis=False)
iota = np.asarray(eq.compute("iota", grid=rg)["iota"])[rg.unique_rho_idx]
out = dict(name=name, variant="ref", weight=0, L=eq.L, M=eq.M, N=eq.N, wall=0, nit=0, hist=[], curves=curves,
           fnorm=float(d["<|F|>_vol"] / d["<|grad(|B|^2)|/2mu0>_vol"]), force_cost=float("nan"),
           beta=float(d["<beta>_vol"]), W=float(d["W"]), iota=iota.tolist(),
           axis_R=np.asarray(eq.axis.R_n).tolist(), axis_Z=np.asarray(eq.axis.Z_n).tolist(),
           has_current=eq.current is not None)
json.dump(out, open(f"/root/work/out/{name}_ref.json", "w"))
print(name, "ref L M N", eq.L, eq.M, eq.N, "fnorm", out["fnorm"], "current?", out["has_current"])
