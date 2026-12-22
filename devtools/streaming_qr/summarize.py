"""Tables and plots of the resolution scan from results/resscan/*.json."""

import glob
import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
D = f"{here}/results/resscan"
runs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(f"{D}/*.json")}
CASES = ["precise_QH", "NCSX"]


def key(d, solver, tag="", chunk=200):
    return f"{d[0]}_{d[1]}_{d[2]}_{d[3]}_{solver}_c{chunk}{tag}"


def state_err(a, b):
    try:
        A, B = np.load(f"{D}/{a}.npz"), np.load(f"{D}/{b}.npz")
    except FileNotFoundError:
        return None
    va, vb = (
        np.concatenate([X[k] for k in ["R_lmn", "Z_lmn", "L_lmn"]]) for X in (A, B)
    )
    return float(np.abs(va - vb).max() / np.abs(va).max())


def compare(kd, ks):
    d, s = runs.get(kd), runs.get(ks)
    if not (d and s and d["ok"] and s["ok"]):
        return None
    k = min(len(d["costs"]), len(s["costs"]))
    c = max(abs(a - b) / abs(a) for a, b in zip(d["costs"][:k], s["costs"][:k]))
    x = state_err(kd, ks)
    return dict(
        cost=c,
        state=x,
        same_nit=d["nit"] == s["nit"],
        ok=bool(c <= 1e-6 and x is not None and x <= 1e-8 and d["nit"] == s["nit"]),
    )


def med(d, q):
    v = d.get("timing", {}).get(q, [])
    return float(np.mean(v[1:])) if len(v) > 1 else None


def f(v, p=2):
    return "-" if v is None else f"{v:.{p}f}"


def cell(d):
    if d is None:
        return "not run"
    return f"{f(d.get('t_step'))}" if d["ok"] else ("OOM" if d.get("oom") else "FAIL")


def reason(d):
    return (
        ""
        if d is None or d["ok"]
        else f"{'OOM' if d.get('oom') else 'fail'}: {d['failed_in']}"
    )


def pick(r, *tags, solver="stream"):
    """First run that finished among tags, else the last that exists (the furthest attempt)."""
    ks = [key(r, solver, t) for t in tags]
    ks = [k for k in ks if k in runs]
    return next((k for k in ks if runs[k]["ok"]), ks[-1] if ks else None)


SER = ["dense", "dense, autotune off", "stream", "stream lean"]
out = [
    "# Resolution scan results\n",
    "`stream`: DESC's own trust-region step. `stream lean`: same step, sqrt(alpha)*I folded into R. "
    "`*`: constraint projection built on the CPU (DESC's nullspace SVD ran out of GPU memory), XLA autotuning off, 1-4 steps; "
    "its nullspace basis differs from DESC's, so its cost history is not comparable with other rows. "
    "Differences are against dense (autotune off where default dense ran out of memory); "
    "pass is cost at every step within 1e-6 relative, final state within 1e-8, same number of steps.\n",
]
summary = {}
for case in CASES:
    rungs = sorted(
        {
            (d["case"], d["L"], d["M"], d["N"])
            for d in runs.values()
            if d["case"] == case
        },
        key=lambda r: r[2],
    )
    out += [
        f"\n## {case}, jac_chunk_size 200\n",
        "| L/M/N | n | m | 8mn GB | 8n² GB | run | groups | steps | s/step | compile s | peak GPU GB | of which setup | nvidia-smi GB | host RSS GB | max cost diff | state diff | result |",
        "|" + "---|" * 17,
    ]
    parts = [
        f"\n### {case}: mean time per part, steps 2 on (s)\n",
        "| L/M/N | run | Jacobian/rows | QR/folds | trust region | residual |",
        "|" + "---|" * 6,
    ]
    rows = []
    for r in rungs:
        ks = [
            pick(r, "", solver="dense"),
            pick(r, "_noautotune", solver="dense"),
            pick(r, "", "_cpu"),
            pick(r, "_lean", "_leancpu"),
        ]
        d = [runs.get(k) for k in ks]
        a = next((x for x in d if x and "n" in x), None)
        if a is None:
            continue
        ref = next((k for k in ks[:2] if k and runs[k]["ok"]), None)
        for nm, k, x in zip(SER, ks, d):
            if x is None:
                continue
            star = "*" if x.get("setup_cpu") else ""
            c = compare(ref, k) if ref and k != ref else None
            if x["ok"]:
                verdict = "ok" if c is None else "pass" if c["ok"] else "FAIL"
            else:
                verdict = reason(x)
            su = x.get("peak_setup_gb")
            out.append(
                f"| {r[1]}/{r[2]}/{r[3]} | {a['n']} | {a['m']} | {a['J_gb']:.2f} | {a['R_gb']:.2f} | {nm}{star} | {x.get('groups', '-')} | {x.get('nit') if x['ok'] else '-'} | "
                f"{f(x.get('t_step'))} | {f(x['compile_s'], 0)} | {f(x['peak_gb'], 1)} | {f(su, 1)} | {f(x['smi_peak_gb'], 1)} | {f(x['rss_gb'], 1)} | "
                f"{'-' if c is None else format(c['cost'], '.1e')} | {'-' if c is None or c['state'] is None else format(c['state'], '.0e')} | {verdict} |"
            )
            if x["ok"]:
                parts.append(
                    f"| {r[1]}/{r[2]}/{r[3]} | {nm}{star} | {f(med(x, 'jac') or med(x, 'rows'))} | {f(med(x, 'qr'))} | {f(med(x, 'tr'))} | {f(med(x, 'fun'), 3)} |"
                )
        rows.append((r, a, d))
    out += parts
    summary[case] = rows
    out += [
        f"\n### {case}: group budget sweep (stream, C=200)\n",
        "| L/M/N | budget GB | groups | rows p | n | s/step | rows s | folds s | compile s | peak GB | failure |",
        "|" + "---|" * 11,
    ]
    for k, d in sorted(runs.items(), key=lambda t: (t[1]["M"], t[1]["budget"])):
        if (
            d["case"] == case
            and d["solver"] == "stream"
            and d["chunk"] == 200
            and (
                d["tag"].startswith("_b")
                or (
                    d["tag"] == ""
                    and any(
                        x["tag"].startswith("_b")
                        and x["M"] == d["M"]
                        and x["case"] == case
                        for x in runs.values()
                    )
                )
            )
        ):
            out.append(
                f"| {d['L']}/{d['M']}/{d['N']} | {d['budget']} | {d.get('groups', '-')} | {d.get('p', '-')} | {d.get('n', '-')} | {cell(d)} | {f(med(d, 'rows'))} | {f(med(d, 'qr'))} | {f(d['compile_s'], 0)} | {f(d['peak_gb'], 1)} | {reason(d)} |"
            )
    out += [
        f"\n### {case}: jac_chunk_size sweep (2 GB groups)\n",
        "| L/M/N | solver | C | s/step | Jacobian/rows s | compile s | peak GB | cost diff vs dense same C | failure |",
        "|" + "---|" * 9,
    ]
    ms = {d["M"] for d in runs.values() if d["case"] == case and d["chunk"] != 200}
    for k, d in sorted(
        runs.items(), key=lambda t: (t[1]["M"], t[1]["solver"], t[1]["chunk"])
    ):
        if d["case"] == case and d["M"] in ms and d["tag"] == "":
            c = (
                compare(k.replace("_stream_", "_dense_"), k)
                if d["solver"] == "stream"
                else None
            )
            out.append(
                f"| {d['L']}/{d['M']}/{d['N']} | {d['solver']} | {d['chunk']} | {cell(d)} | {f(med(d, 'jac') or med(d, 'rows'))} | {f(d['compile_s'], 0)} | {f(d['peak_gb'], 1)} | {'-' if c is None else format(c['cost'], '.0e')} | {reason(d)} |"
            )

INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
STY = [
    ("dense", "#257de0", "o"),
    ("dense, XLA autotuning off", "#f2a600", "D"),
    ("streaming, DESC trust-region step", "#f47230", "s"),
    ("streaming, lean trust-region step", "#00b894", "^"),
]
plt.rcParams.update(
    {
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": "#bbbbbb",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def setup(ylabel, name, draw):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, case in zip(axs, CASES):
        draw(ax, summary[case])
        ax.set(xscale="log", title=case, xlabel="reduced unknowns n")
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        n = [a["n"] for _, a, _ in summary[case]]
        tick = n[::2]
        ax.set_xticks(tick, [f"{x/1000:.1f}k" for x in tick])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axs[0].set_ylabel(ylabel)
    h, l = axs[0].get_legend_handles_labels()
    for hh, ll in zip(*axs[1].get_legend_handles_labels()):
        if ll not in l:
            h.append(hh)
            l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(f"{here}/results/{name}.png", dpi=180)


def mem(ax, rows):
    n = np.array([a["n"] for _, a, _ in rows])
    ax.plot(
        n,
        [a["J_gb"] for _, a, _ in rows],
        "--",
        color="#999999",
        lw=1.2,
        label="8mn (dense J)",
    )
    ax.plot(
        n,
        [a["R_gb"] for _, a, _ in rows],
        ":",
        color="#999999",
        lw=1.5,
        label="8n² (streaming R)",
    )
    lim = next(a["mem_limit"] for _, a, _ in rows) / 1e9
    ax.axhline(lim, color=INK2, lw=0.8)
    ax.text(n[0], lim * 1.08, f"JAX memory limit {lim:.0f} GB", fontsize=8, color=INK2)
    for i, (lab, c, mk) in enumerate(STY):
        ok = [(a["n"], d[i]["peak_gb"]) for _, a, d in rows if d[i] and d[i]["ok"]]
        bad = [a["n"] for _, a, d in rows if d[i] and not d[i]["ok"]]
        ax.plot(
            *(zip(*ok) if ok else ([], [])),
            marker=mk,
            color=c,
            lw=2,
            ms=6,
            mec="white",
            mew=0.8,
            label=lab,
        )
        if bad:
            ax.plot(
                bad,
                [lim * 0.88 * 0.82**i] * len(bad),
                "x",
                color=c,
                ms=7,
                mew=2,
                label=f"out of memory (height arbitrary): {lab}",
            )
    ax.set_yscale("log")


def tim(ax, rows):
    for i, (lab, c, mk) in enumerate(STY):
        ok = [
            (a["n"], d[i]["t_step"])
            for _, a, d in rows
            if d[i] and d[i]["ok"] and d[i].get("t_step")
        ]
        ax.plot(
            *(zip(*ok) if ok else ([], [])),
            marker=mk,
            color=c,
            lw=2,
            ms=6,
            mec="white",
            mew=0.8,
            label=lab,
        )
    ax.set_yscale("log")


def ratio(ax, rows):
    ax.axhline(1, color=INK2, lw=0.8)
    for i, (lab, c, mk) in list(enumerate(STY))[2:]:
        ok = [
            (a["n"], d[i]["t_step"] / b["t_step"])
            for _, a, d in rows
            for b in [next((x for x in d[:2] if x and x["ok"]), None)]
            if b and d[i] and d[i]["ok"]
        ]
        ax.plot(
            *(zip(*ok) if ok else ([], [])),
            marker=mk,
            color=c,
            lw=2,
            ms=6,
            mec="white",
            mew=0.8,
            label=lab,
        )
    ax.set_yscale("log")
    ax.set_yticks(
        [0.8, 1, 1.25, 1.5, 2, 3, 4, 5], ["0.8", "1", "1.25", "1.5", "2", "3", "4", "5"]
    )
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


setup("peak GPU memory (GB)", "memory_vs_n", mem)
setup("mean time per step, steps 2 on (s)", "time_vs_n", tim)
setup("time per step, streaming / dense", "ratio_vs_n", ratio)
open(f"{here}/results/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
