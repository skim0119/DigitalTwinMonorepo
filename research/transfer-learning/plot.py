"""Exploratory cross-session learning curves from evaluate.py."""
import csv

import matplotlib.pyplot as plt
import numpy as np

from evaluate import BUDGETS, DATA

with (DATA / "scores.csv").open() as f:
    rows = list(csv.DictReader(f))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
for ax, title, series in zip(axes, ["Few-shot calibration", "Effect of source selection"], [
    [("direct0", "Direct · target only"), ("hybrid0", "Hybrid · target only"),
     ("gain", "Twin · calibrated gain"), ("poolHybrid", "Hybrid · 320 + target")],
    [("poolDirect", "Direct · 320 + target"), ("matchedDirect", "Direct · 170 + target"),
     ("matchedHybrid", "Hybrid · 170 + target"), ("poolHybrid", "Hybrid · 320 + target")],
]):
    for (key, label), color, style in zip(series, ["#b24824", "#4063a3", "#68657c", "#00826d"],
                                         ["-", "--", ":", "-"]):
        values = [np.mean([float(r[key] or "nan") for r in rows if int(r["k"]) == k])
                  for k in BUDGETS]
        ax.plot(range(len(values)), values, style, marker="o", ms=4, lw=2,
                label=label, color=color)
    ax.set_title(title, loc="left", weight="bold")
    ax.set_xticks(range(len(BUDGETS)), BUDGETS)
    ax.set_xlabel("Later trajectories used for calibration")
    ax.set_ylabel("Mean tip RMSE (mm)")
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 1))
axes[1].set_ylim(20.4, 26.5)
fig.savefig(DATA / "curves.png", dpi=160)
