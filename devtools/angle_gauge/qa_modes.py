"""How many Fourier modes does a boundary (and the solved interior) need in the Henneberg angle?"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from desc.examples import get
from desc.grid import LinearGrid
from desc.equilibrium import Equilibrium
from henneberg import reparam_boundary, curve_dist, henneberg_violation

name = sys.argv[1]
eq = get(name)
a = float(eq.compute("a")["a"])
surf = eq.surface
print(f"== {name}: NFP {eq.NFP}, boundary (M,N)=({surf.M},{surf.N}), a={a:.3f}")
best = None
for af in (1, -1, 2, -2):
    for s in (-1, 1):
        v = henneberg_violation(surf, af, s) / a
        print(f"  violation af={af:+d} s={s:+d}: {v:.2e} a")
for af, s in [(1, -1), (-1, -1), (1, 1), (-1, 1)]:
    try:
        h, jump = reparam_boundary(surf, af, s, M=24, N=24, nth=4096, ntheta_fit=120, nphi=120)
    except Exception as e:
        print(f"  reparam af={af} s={s} failed: {e}"); continue
    d = curve_dist(h, surf, nphi=16, n=4000) / a
    print(f"  reparam af={af:+d} s={s:+d}: worst jump {jump:.2e}, refit distance at (24,24) {d:.1e} a, viol {henneberg_violation(h, af, s)/a:.1e} a")
    if best is None or d < best[0]:
        best = (d, af, s, h)
d0, af, s, h = best
print(f"  using af={af}, s={s}")
print("  boundary truncation distance (Henneberg angle vs DESC's own angle), in units of a:")
for M, N in [(6, 6), (8, 8), (8, 10), (8, 12), (10, 10), (10, 12), (12, 12), (12, 16), (16, 16), (16, 20)]:
    ht = h.copy(); ht.change_resolution(M=M, N=N)
    st = surf.copy(); st.change_resolution(M=min(M, surf.M), N=min(N, surf.N))
    print(f"   ({M:2d},{N:2d}) henn {curve_dist(ht, surf, nphi=16, n=3000)/a:.1e}   own {curve_dist(st, surf, nphi=16, n=3000)/a:.1e}")

# interior: relabel the solved example equilibrium's surfaces and fit into (L,M,N)
rhos = np.linspace(0.05, 1.0, 30)
Mh, Nh = 24, 24
th = np.linspace(0, 2 * np.pi, 2 * Mh + 6, endpoint=False)
ph = np.linspace(0, 2 * np.pi / eq.NFP, 2 * Nh + 6, endpoint=False)
g = LinearGrid(theta=th, zeta=ph, NFP=eq.NFP)
Rs, Zs, nodes = [], [], []
for r in rhos:
    sr = eq.get_surface_at(rho=r)
    hr, _ = reparam_boundary(sr, af, s, M=Mh, N=Nh, nth=4096, ntheta_fit=120, nphi=120)
    dd = hr.compute(["R", "Z"], grid=g)
    Rs.append(np.asarray(dd["R"])); Zs.append(np.asarray(dd["Z"]))
    nd = np.array(g.nodes); nd[:, 0] = r; nodes.append(nd)
nodes = np.concatenate(nodes); R = np.concatenate(Rs); Z = np.concatenate(Zs)
go = LinearGrid(rho=rhos, theta=th, zeta=ph, NFP=eq.NFP)
Ro = np.asarray(eq.compute("R", grid=go)["R"]); Zo = np.asarray(eq.compute("Z", grid=go)["Z"])
print("  interior fit error of the solved example (max over R,Z, rms / max, units of a):")
for L, M, N in [(8, 8, 8), (12, 12, 12), (16, 12, 16), (16, 16, 16), (20, 16, 20)]:
    tgt = Equilibrium(L=L, M=M, N=N, NFP=eq.NFP, sym=True)
    out = []
    for B, y, yo in [(tgt.R_basis, R, Ro), (tgt.Z_basis, Z, Zo)]:
        A = np.asarray(B.evaluate(nodes)); c, *_ = np.linalg.lstsq(A, y, rcond=None); r1 = A @ c - y
        Ao = np.asarray(B.evaluate(go.nodes)); co, *_ = np.linalg.lstsq(Ao, yo, rcond=None); r2 = Ao @ co - yo
        out.append((np.sqrt(np.mean(r1**2)), np.abs(r1).max(), np.sqrt(np.mean(r2**2)), np.abs(r2).max()))
    o = np.max(np.array(out), 0) / a
    print(f"   ({L},{M},{N}) henn {o[0]:.1e}/{o[1]:.1e}   own {o[2]:.1e}/{o[3]:.1e}")
