"""Figure for the high-L comparison write-up: flux-surface force error against rho.

Usage: python plot_highL.py OUT.jpg  (reads exp_<device>_<label>.npz in this folder)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

panels = [
    ("NCSX", "from stored surfaces", [("reference", "stored L=24", "0.55"), ("zern_L24", "Zernike L=24", "#2a6fc4"),
                                       ("p3_L16_cut0.5_nq3", "spline deg 3, 16 int.", "#c8551f"),
                                       ("p5_L12_cut0.5_nq4", "spline deg 5, 12 int.", "#e8a07a")]),
    ("ARIES-CS", "from stored surfaces", [("reference", "stored L=24", "0.55"), ("zern_L24", "Zernike L=24", "#2a6fc4"),
                                           ("p3_L16_cut0.5_nq3", "spline deg 3, 16 int.", "#c8551f")]),
    ("HELIOTRON", "from the default guess", [("reference", "stored L=24", "0.55"), ("z_direct", "Zernike, outright", "#2a6fc4"),
                                              ("z_cont", "Zernike, continuation", "#7fb0e6"),
                                              ("s_direct", "spline, outright", "#c8551f"),
                                              ("s_cont", "spline, continuation", "#e8a07a")]),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.0), sharey=False)
for ax, (dev, sub, runs) in zip(axes, panels):
    for lab, name, col in runs:
        f = f"exp_{dev}_{lab}.npz"
        if not os.path.exists(f):
            continue
        d = np.load(f)
        ls = "--" if lab == "reference" else "-"
        ax.semilogy(d["rho"], d["F_rho"], ls, color=col, lw=1.6, label=name)
    ax.set_title(f"{dev} ({sub})", fontsize=11)
    ax.set_xlabel(r"$\rho$")
    ax.grid(alpha=0.3, which="both")
    if dev == "HELIOTRON":
        ax.set_ylim(1.5e-5, None)
        ax.legend(fontsize=7.5, frameon=False, loc="lower center", ncol=2)
    else:
        ax.legend(fontsize=8, frameon=False)
axes[0].set_ylabel("normalized force error on surface")
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=130, pil_kwargs={"quality": 88})
print("wrote", sys.argv[1])
