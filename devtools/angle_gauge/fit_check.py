"""Can the plain solve's equilibrium, relabelled to the Henneberg angle, be held by the (L,M,N) basis?"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import desc.io
from desc.grid import LinearGrid
from henneberg import reparam_boundary
f, L, M, N = sys.argv[1], *map(int, sys.argv[2:5])
eq = desc.io.load("/root/work/out/" + f)
a = float(eq.compute("a")["a"])
from desc.equilibrium import Equilibrium
tgt = Equilibrium(L=L, M=M, N=N, NFP=eq.NFP, sym=True)
rhos = np.linspace(0.05, 1.0, 3 * L)
nth, nph = 3 * M + 6, 3 * N + 6
th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
ph = np.linspace(0, 2 * np.pi / eq.NFP, nph, endpoint=False)
Rs, Zs, nodes = [], [], []
for r in rhos:
    s = eq.get_surface_at(rho=r)
    h, _ = reparam_boundary(s, 1, -1, M=2 * M + 4, N=N + 6, nth=2048, ntheta_fit=8 * M + 16, nphi=4 * (N + 6) + 8)
    g = LinearGrid(theta=th, zeta=ph, NFP=eq.NFP)
    d = h.compute(["R", "Z"], grid=g)
    Rs.append(np.asarray(d["R"])); Zs.append(np.asarray(d["Z"]))
    nd = np.array(g.nodes); nd[:, 0] = r; nodes.append(nd)
nodes = np.concatenate(nodes); R = np.concatenate(Rs); Z = np.concatenate(Zs)
for name, B, y in [("R", tgt.R_basis, R), ("Z", tgt.Z_basis, Z)]:
    A = np.asarray(B.evaluate(nodes))
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = A @ c - y
    print(f"{f} -> basis ({L},{M},{N}) Henneberg-angle fit of {name}: rms {np.sqrt(np.mean(res**2))/a:.1e} a, max {np.max(np.abs(res))/a:.1e} a")
# same for the plain solve's own angle (reference: how well the basis holds its own solution)
for name, key in [("R", "R"), ("Z", "Z")]:
    g = LinearGrid(rho=rhos, theta=th, zeta=ph, NFP=eq.NFP)
    y = np.asarray(eq.compute(key, grid=g)[key])
    B = tgt.R_basis if key == "R" else tgt.Z_basis
    A = np.asarray(B.evaluate(g.nodes))
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = A @ c - y
    print(f"   own angle fit of {name}: rms {np.sqrt(np.mean(res**2))/a:.1e} a, max {np.max(np.abs(res))/a:.1e} a")
