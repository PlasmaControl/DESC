"""Collect the comparison results into one JSON table for the write-up."""
import json, os
import numpy as np

out = {}
for name in ["NCSX", "ARIES-CS", "HELIOTRON"]:
    p = f"experiments_{name}.json"
    rows = json.load(open(p)) if os.path.exists(p) else []
    ref = np.load(f"exp_{name}_reference.npz")
    out[name] = dict(ref_F=float(ref["F_norm"]), rows=[r for r in rows if not r.get("fitonly")],
                     fits=[r for r in rows if r.get("fitonly")])
out["heliotron_runs"] = json.load(open("heliotron_runs.json"))
json.dump(out, open("comparison_tables.json", "w"), indent=1)
for k, v in out.items():
    if k == "heliotron_runs":
        continue
    print(k, "ref F", v["ref_F"])
    for r in v["rows"]:
        t = r.get("solve_time_s"); it = r.get("iterations")
        print("  %-22s %-8s modes %5s F %.2e dR %.1e dZ %.1e dprof %.1e time %s it %s" % (
            r["label"], r["basis"], r.get("modes"), r["F_norm"], r["dR_max"], r["dZ_max"],
            r["dprofile_max_rel"], "%.0f" % t if t else "-", it))
for r in out["heliotron_runs"]:
    print(" ", r)
