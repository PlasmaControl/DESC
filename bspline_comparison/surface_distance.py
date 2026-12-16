"""Geometric distance between flux surfaces of a solved equilibrium and the stored example.

Usage: python surface_distance.py NAME FILE [FILE...]
(set REF=other.h5 to compare against another saved solution instead of the stored one)
For each rho surface and toroidal plane, max over the surface points of the distance to
the stored surface's cross-section curve. Independent of the poloidal angle (so of lambda
and of how theta is parametrized), unlike the R, Z differences at fixed straight field
line angles in experiments.py.
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import desc.examples, desc.io
from desc.grid import LinearGrid

name = sys.argv[1]
ref = desc.io.load(os.environ["REF"]) if os.environ.get("REF") else desc.examples.get(name)
if isinstance(ref, (list, tuple)):
    ref = ref[-1]
rhos = np.array([float(x) for x in os.environ.get("RHOS", "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95").split(",")])
zetas = np.linspace(0, 2 * np.pi / ref.NFP, 6, endpoint=False)


def section(eq, nt):
    g = LinearGrid(rho=rhos, theta=np.linspace(0, 2 * np.pi, nt, endpoint=False), zeta=zetas, NFP=eq.NFP)
    d = eq.compute(["R", "Z"], grid=g)
    # LinearGrid order: theta fastest, then rho, then zeta
    return d["R"].reshape(len(zetas), len(rhos), nt), d["Z"].reshape(len(zetas), len(rhos), nt)


Rr, Zr = section(ref, 1024)
for f in sys.argv[2:]:
    eq = desc.io.load(f)
    if isinstance(eq, (list, tuple)):
        eq = eq[-1]
    Rs, Zs = section(eq, 96)
    out = np.zeros(len(rhos))
    for k in range(len(zetas)):
        for i in range(len(rhos)):
            # distance from each sample to the closed polyline through the stored surface
            aR, aZ = Rr[k, i], Zr[k, i]
            bR, bZ = np.roll(aR, -1), np.roll(aZ, -1)
            dR, dZ = bR - aR, bZ - aZ
            pR, pZ = Rs[k, i][:, None], Zs[k, i][:, None]
            t = np.clip(((pR - aR) * dR + (pZ - aZ) * dZ) / (dR**2 + dZ**2), 0, 1)
            d = np.hypot(aR + t * dR - pR, aZ + t * dZ - pZ).min(axis=1)
            out[i] = max(out[i], d.max())
    print("%-40s max %.2e m   by rho: %s" % (f, out.max(), " ".join("%.1e" % v for v in out)), flush=True)
