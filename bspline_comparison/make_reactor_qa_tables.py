"""Print the markdown tables of REACTOR_QA_RESULTS.md from the reactor QA run files.

    python make_reactor_qa_tables.py

Reads reactor_qa_runs.json (one JSON row per run), reactor_qa_compare_vs_z_L32.json
(from reactor_qa_compare.py) and reactor_qa_iota_profiles.json (iota at fixed rho).
"""

import json

c = json.load(open("reactor_qa_compare_vs_z_L32.json"))["runs"]
ip = json.load(open("reactor_qa_iota_profiles.json"))
runs = {}
for line in open("reactor_qa_runs.json"):
    if line.strip():
        d = json.loads(line)
        runs[d["label"]] = d
RHO = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
imax = max(ip["z_L32"])
KNOTS = {"uniform": "uniform knots", "edge": "knots packed at edge",
         "ends": "knots packed at axis and edge"}


def name(k):
    o = runs[k]["opts"]
    if o["basis"] == "zernike":
        return f"Zernike L={o['L']}"
    s = (f"Spline deg {o['degree']}, {o['L']} intervals, "
         f"{KNOTS[o.get('knots', 'uniform').split(':')[0]]}")
    return s + (", no radial cut" if o.get("cut") == "0" else "")


def minutes(k):
    """Actual wall time, and wall time scaled to the 155-iteration protocol for the two
    Zernike runs that used a longer one (L=24, L=32)."""
    r = runs[k]
    t = r["wall"] / 60
    return t, (t * 155 / r["nit"] if r["nit"] > 155 else t)


HDR = ("| Run | Unknowns | Time (min) | Time, 155-iteration protocol (min) | Peak memory (GB) "
       "| Force error | iota error at rho 0.05 | Worst iota error | Surface error rho<0.3 (cm) "
       "| Worst surface error (cm) | Bootstrap current error |\n" + "|---" * 11 + "|")


def row(k):
    v, r = c[k], runs[k]
    t, tn = minutes(k)
    near = abs(ip[k][1] - ip["z_L32"][1]) / imax * 100
    return (f"| {name(k)} | {r['dim_x']} | {t:.0f} | {tn:.0f} | {r['peak_rss_GB']:.1f} "
            f"| {r['F_norm']:.1e} | {near:.1f}% | {100 * v['iota_err']:.1f}% "
            f"| {v['surf_inner_mm'] / 10:.1f} | {v['surf_max_mm'] / 10:.1f} "
            f"| {100 * v['current_err']:.1f}% |")


def ref_row():
    r = runs["z_L32"]
    t, tn = minutes("z_L32")
    return (f"| Zernike L=32 (reference) | {r['dim_x']} | {t:.0f} | {tn:.0f} "
            f"| {r['peak_rss_GB']:.1f} | {r['F_norm']:.1e} | | | | | |")


SUMMARY = ["z_L16", "z_L20", "z_L24", "s_p3_L16_ends", "s_p5_L12_ends", "s_p5_L16_ends",
           "s_p7_L12_ends"]
ALL = ["z_L8", "z_L12", "z_L16", "z_L20", "z_L24", "s_p5_L8", "s_p5_L8_edge", "s_p5_L12",
       "s_p5_L12_edge", "s_p5_L12_ends", "s_p5_L12_ends_cut0", "s_p5_L16_edge",
       "s_p5_L16_ends", "s_p7_L12_ends", "s_p3_L16_ends"]

print("<!-- summary -->")
print(HDR)
for k in SUMMARY:
    print(row(k))
print(ref_row())
print("\n<!-- all runs -->")
print(HDR)
for k in ALL:
    print(row(k))
print(ref_row())
print("\n<!-- iota profiles -->")
print("| Run | " + " | ".join(f"rho {x}" for x in RHO) + " |")
print("|---" * (len(RHO) + 1) + "|")
for k in ["z_L32"] + ALL:
    print(f"| {name(k)} | " + " | ".join(f"{x:.4f}" for x in ip[k]) + " |")
