"""Compare reactor QA runs against a reference solution.

Usage: python reactor_qa_compare.py REF_LABEL [LABEL ...]   (all rows if no labels given)

For each run in reactor_qa_runs.json: max distance between flux surfaces and the
reference's (R, Z cross-sections at 6 toroidal planes, rho 0.1..1, independent of theta
parametrization), max |iota - iota_ref| over rho in [0.05, 1] relative to max |iota_ref|,
the same for the toroidal current, plus time and memory. Writes reactor_qa_compare.json.
"""

import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np

import desc.io
from desc.grid import LinearGrid

HERE = os.path.dirname(os.path.abspath(__file__))
rows = {}
for line in open(os.path.join(HERE, "reactor_qa_runs.json")):
    r = json.loads(line)
    rows[r["label"]] = r
ref_label = sys.argv[1]
labels = sys.argv[2:] or list(rows)
ref = desc.io.load(os.path.join(HERE, rows[ref_label]["file"]))

rhos = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
zetas = np.linspace(0, 2 * np.pi / ref.NFP, 6, endpoint=False)
rho1 = np.linspace(0.05, 1, 96)
g1 = LinearGrid(rho=rho1, M=ref.M_grid, N=ref.N_grid, NFP=ref.NFP, sym=ref.sym)


def section(eq, nt):
    g = LinearGrid(rho=rhos, theta=np.linspace(0, 2 * np.pi, nt, endpoint=False),
                   zeta=zetas, NFP=eq.NFP)
    d = eq.compute(["R", "Z"], grid=g)
    return (d["R"].reshape(len(zetas), len(rhos), nt),
            d["Z"].reshape(len(zetas), len(rhos), nt))


def profiles(eq):
    d = eq.compute(["iota", "current"], grid=g1)
    return g1.compress(d["iota"]), g1.compress(d["current"])


# force error near the axis: surface average of |F| / <|grad(|B|^2)|/2mu0>_vol
rho_in = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3])
gF = LinearGrid(rho=rho_in, M=2 * ref.M_grid, N=2 * ref.N_grid, NFP=ref.NFP, sym=ref.sym)


def force_inner(eq):
    from desc.grid import QuadratureGrid

    d = eq.compute(["|F|", "sqrt(g)"], grid=gF)
    dn = eq.compute(["<|grad(|B|^2)|/2mu0>_vol"],
                    grid=QuadratureGrid(2 * ref.L_grid + 8, 2 * ref.M_grid, 2 * ref.N_grid,
                                        ref.NFP))
    w = np.abs(d["sqrt(g)"]) * gF.weights
    num = gF.compress(gF.expand(np.bincount(gF.inverse_rho_idx, w * d["|F|"])))
    den = gF.compress(gF.expand(np.bincount(gF.inverse_rho_idx, w)))
    return num / den / float(dn["<|grad(|B|^2)|/2mu0>_vol"])


Rr, Zr = section(ref, 1024)
iota_r, cur_r = profiles(ref)
out = {}
for lab in labels:
    row = rows[lab]
    eq = desc.io.load(os.path.join(HERE, row["file"]))
    Rs, Zs = section(eq, 128)
    dist = np.zeros(len(rhos))
    for k in range(len(zetas)):
        for i in range(len(rhos)):
            aR, aZ = Rr[k, i], Zr[k, i]
            dR, dZ = np.roll(aR, -1) - aR, np.roll(aZ, -1) - aZ
            pR, pZ = Rs[k, i][:, None], Zs[k, i][:, None]
            t = np.clip(((pR - aR) * dR + (pZ - aZ) * dZ) / (dR**2 + dZ**2), 0, 1)
            dist[i] = max(dist[i], np.hypot(aR + t * dR - pR, aZ + t * dZ - pZ).min(1).max())
    iota, cur = profiles(eq)
    inner = rho1 < 0.3
    fin = force_inner(eq)
    out[lab] = dict(
        iota_err_inner=float(np.max(np.abs(iota - iota_r)[inner]) / np.max(np.abs(iota_r))),
        surf_inner_mm=float(1e3 * dist[rhos < 0.3].max()),
        F_inner_by_rho=fin.round(6).tolist(),
        surf_max_mm=1e3 * dist.max(),
        surf_by_rho_mm=(1e3 * dist).round(3).tolist(),
        iota_err=float(np.max(np.abs(iota - iota_r)) / np.max(np.abs(iota_r))),
        iota_err_rho=float(rho1[np.argmax(np.abs(iota - iota_r))]),
        current_err=float(np.max(np.abs(cur - cur_r)) / np.max(np.abs(cur_r))),
        iota_axis=float(iota[0]), iota_edge=float(iota[-1]),
        **{k: row[k] for k in ["wall", "solve", "nit", "picard", "picard_change", "F_norm",
                               "peak_rss_GB", "dim_x"]},
    )
    o = out[lab]
    print(f"{lab:22s} surf {o['surf_max_mm']:8.3f} mm  iota {o['iota_err']:.2e} "
          f"(rho {o['iota_err_rho']:.2f})  I {o['current_err']:.2e}  wall {o['wall']:7.0f} s"
          f"  mem {o['peak_rss_GB']:.1f} GB  F {o['F_norm']:.2e}  pic {o['picard']}"
          f"  | rho<0.3: surf {o['surf_inner_mm']:.3f} mm iota {o['iota_err_inner']:.1e}"
          f" F {' '.join('%.1e' % v for v in fin)}", flush=True)
json.dump(dict(reference=ref_label, runs=out),
          open(os.path.join(HERE, f"reactor_qa_compare_vs_{ref_label}.json"), "w"), indent=1)
