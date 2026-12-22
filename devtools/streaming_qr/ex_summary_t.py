import json, re, numpy as np
import os
D = os.environ.get("OUT", "results/examples")
names = ["SOLOVEV","DSHAPE","DSHAPE_CURRENT","precise_QA","precise_QH","reactor_QA","HELIOTRON","ATF","ESTELL","WISTELL-A","HSX","W7-X","ARIES-CS","NCSX"]
def res(path):
    try:
        for l in open(path):
            if l.startswith("RESULT"): return json.loads(l[7:])
    except FileNotFoundError: pass
def dense_hist(path):
    return [float(m.group(3)) for l in open(path) if (m := re.match(r"^\s+(\d+)\s+(\d+)\s+([0-9.e+-]+)", l))]
rows = []
for n in names:
    d, s = res(f"{D}/{n}_dense_t.log"), res(f"{D}/{n}_stream_t.log")
    if not d or not s: print(n, "missing"); continue
    hd, hs = dense_hist(f"{D}/{n}_dense_t.log"), s["hist"]
    k = min(len(hd), len(hs))
    yd, ys = np.load(f"{D}/{n}_dense_t_y.npy"), np.load(f"{D}/{n}_stream_t_b0.25_y.npy")
    r = dict(name=n, LMN=f"{d['L']}/{d['M']}/{d['N']}", n=d["n_red"], dim_f=d["dim_f"], J_gb=d["dim_f"] * d["n_red"] * 8 / 1e9,
             groups=s["groups"], nit=(d["nit"], s["nit"]), cost=(d["cost"], s["cost"]), F=(d["F_norm"], s["F_norm"]),
             hist_rel=max(abs(hd[i] - hs[i]) / hd[i] for i in range(k)), y_rel=float(np.linalg.norm(yd - ys) / np.linalg.norm(yd)),
             t=(d["t_solve"], s["t_solve"]), wall=(d["wall"], s["wall"]), rss=(d["rss"], s["rss"]), rows_s=s["rows_s"], qr_s=s["qr_s"])
    rows.append(r)
    print(f"{n:15s} {r['LMN']:9s} n {r['n']:5d} J {r['J_gb']:.3f}GB g {r['groups']} cost {r['cost'][0]:.4e}/{r['cost'][1]:.4e} "
          f"F {r['F'][0]:.3e}/{r['F'][1]:.3e} hist {r['hist_rel']:.1e} y {r['y_rel']:.1e} t {r['t'][0]:.0f}/{r['t'][1]:.0f} ({r['t'][1]/r['t'][0]:.2f}x) "
          f"rss {r['rss'][0]:.2f}/{r['rss'][1]:.2f} rows {r['rows_s']:.0f} qr {r['qr_s']:.0f}")
json.dump(rows, open(f"{D}/summary_t.json", "w"), indent=1)
