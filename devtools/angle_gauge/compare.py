"""Summarise runs: iterations/time to reach force-cost targets, final errors, and
gauge-invariant differences from the baseline (variant 'none')."""
import glob, json, sys
import numpy as np


def _pt_to_poly(a, b):
    # distance from each point of a to closed polyline b
    b0 = b
    b1 = np.roll(b, -1, axis=0)
    seg = b1 - b0
    L2 = (seg**2).sum(-1)
    t = ((a[:, None, :] - b0[None]) * seg[None]).sum(-1) / L2[None]
    t = np.clip(t, 0, 1)
    proj = b0[None] + t[..., None] * seg[None]
    return np.sqrt(((a[:, None, :] - proj) ** 2).sum(-1)).min(1)


def curve_dist(c1, c2):
    a, b = np.array(c1).T, np.array(c2).T  # (n,2)
    d1, d2 = _pt_to_poly(a, b), _pt_to_poly(b, a)
    return 0.5 * (d1.mean() + d2.mean()), max(d1.max(), d2.max())


def first_hit(hist, tgt):
    for i, h in enumerate(hist):
        if h[1] <= tgt:
            return i + 1, h[0]
    return None, None


names = sys.argv[1:] or ["DSHAPE", "HELIOTRON", "W7-X", "NCSX"]
for name in names:
    runs = {}
    for f in sorted(glob.glob(f"/root/work/out/{name}_*.json")):
        r = json.load(open(f))
        key = r["variant"] + ("" if r["variant"] in ("none",) or r["variant"].startswith("lam") else f"(w={r['weight']:g})")
        key += f" [{r['L']},{r['M']},{r['N']}]"
        tag = f.rsplit("_", 1)[-1][:-5] if f.rsplit("_", 1)[-1][:-5] in ("rep", "r2") else ""
        key += f" {tag}" if tag else ""
        runs[key] = r
    if not runs:
        continue
    base = {k: v for k, v in runs.items() if k.startswith("none") or k.startswith("ref")}
    print(f"\n=== {name} ===")
    hdr = f"{'variant':26s} {'it':>4s} {'wall s':>7s} {'final cost':>10s} {'<|F|>/<|grad B^2/2mu0|>':>24s}  it/time to cost<=1e-6  <=1e-8  <=1e-10"
    print(hdr)
    for k, r in runs.items():
        if k.startswith("ref"):
            print(f"{k:26s} (DESC example file)  <|F|>/<|grad B^2/2mu0|> = {r['fnorm']:.2e}")
            continue
        hits = []
        for t in (1e-6, 1e-8, 1e-10):
            i, tt = first_hit(r["hist"], t)
            hits.append(f"{i}/{tt:.0f}s" if i else "  -  ")
        print(f"{k:26s} {r['nit']:4d} {r['wall']:7.1f} {r['force_cost']:10.2e} {r['fnorm']:24.2e}  " + "  ".join(f"{h:>10s}" for h in hits))
    for bk, b in base.items():
        a_min = None
        for k, r in runs.items():
            if k == bk or k.startswith("ref") or (not bk.startswith("ref") and (r["L"], r["M"], r["N"]) != (b["L"], b["M"], b["N"])):
                continue
            dm = [curve_dist(r["curves"][c], b["curves"][c]) for c in b["curves"]]
            # minor radius estimate from the rho=0.75 curve extent
            c = np.array(b["curves"]["0.75_0"])
            a = 0.5 * (c[1].max() - c[1].min()) / 0.75
            print(
                f"  {k:24s} vs {bk}: surface mean/max dist {max(x[0] for x in dm)/a:.1e}/{max(x[1] for x in dm)/a:.1e} a,"
                f" d<beta>/<beta> {abs(r['beta']-b['beta'])/max(abs(b['beta']),1e-300):.1e}, dW/W {abs(r['W']-b['W'])/abs(b['W']):.1e},"
                f" max|d iota| {np.max(np.abs(np.array(r['iota'])-np.array(b['iota']))):.1e},"
                f" axis dR0 {abs(r['axis_R'][len(r['axis_R'])//2]-b['axis_R'][len(b['axis_R'])//2])/a:.1e} a"
            )
