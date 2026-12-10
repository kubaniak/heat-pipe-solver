"""Small multiples: outer-wall temperature profiles at the three experimental times, one panel per model variant."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "2d"))

import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SP = os.path.join(HERE, "results")
REPO = os.path.join(HERE, "..", "..")
opts = dict(a[2:].split("=", 1) for a in sys.argv[2:] if a.startswith("--"))
variants = [a.split("=", 1) for a in sys.argv[2:] if not a.startswith("--")]   # name=Title
outfile = sys.argv[1]
exp = {1038: "Faghiri_17_3.csv", 1998: "Faghiri_33_3.csv", 2958: "Faghiri_49_3.csv"}
colors = {1038: "#257de0", 1998: "#f47230", 2958: "#00b894"}   # categorical slots 1-3
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

ncol = int(opts.get("ncol", 2 if len(variants) > 1 else 1))
nrow = int(np.ceil(len(variants) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 3.6 * nrow), sharex=True, sharey=opts.get("sharey", "1") == "1", squeeze=False)
if "ylim" in opts:
    for ax in axes.flat: ax.set_ylim(*map(float, opts["ylim"].split(",")))
for ax, (name, title) in zip(axes.flat, variants):
    d = np.load(os.path.join(SP, f"res_{name}.npz"))
    times = list(d["times"])
    for t_exp, f in exp.items():
        df = pd.read_csv(f"{REPO}/Faghri_Data/{f}")
        ax.plot(df["x"], df["y"], "o", ms=6, mfc="white", mec=colors[t_exp], mew=2, zorder=3)
        if any(abs(t - t_exp) < 0.05 for t in times):
            i = int(np.argmin([abs(t - t_exp) for t in times]))
            ax.plot(d["z_wall"], d["T_wall"][i], color=colors[t_exp], lw=2, label=f"{t_exp/60:.1f} min")
    ax.set_title(title, fontsize=10.5, color=TXT, loc="left")
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#b0b0b0")
    ax.tick_params(colors=TXT2, labelsize=9)
    ax.axvspan(0.02, 0.073, color="#f2a600", alpha=0.15, lw=0)
    ax.axvline(0.69, color="#b0b0b0", lw=1, ls=":")
for ax in axes[-1]: ax.set_xlabel("axial position z [m]", color=TXT2, fontsize=9.5)
for ax in axes[:, 0]: ax.set_ylabel("outer wall T [K]", color=TXT2, fontsize=9.5)
for ax in axes.flat[len(variants):]: ax.set_visible(False)
h, l = axes.flat[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], ls="", marker="o", mfc="white", mec=TXT2, mew=2)); l.append("experiment (Faghri), same colour = same time")
h.append(plt.Rectangle((0, 0), 1, 1, color="#f2a600", alpha=0.3)); l.append("heater 0.02–0.073 m")
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(outfile, dpi=150)
print("saved", outfile)
