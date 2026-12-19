"""Summarize paired simulations and plot per-lap peak forces."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parent / "build/async"
a = np.genfromtxt(
    out / "trials.csv", names=True, dtype=None, encoding="utf8", delimiter=","
)
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    }
)
labels = [
    "Feedback\nOFF",
    "Local\nLIF",
    "Hold last\ncommand",
    "CPG buffer\nonly",
    "Asynchronous\nwith decay",
]
modes = ["off", "local", "hold", "buffered", "async"]
colors = ["#6b6b6b", "#215898", "#b7602c", "#9569a5", "#007566"]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
results = []
for p in (40, 20, 6):
    for case in ("clear", "middle", "distal"):
        group = a[(a["period"] == p) & (a["case"] == case)]
        local = group[group["mode"] == "local"]
        off = group[group["mode"] == "off"]
        for m in modes + ["paced", "async_tail"]:
            b = group[group["mode"] == m]
            assert len(b) == 24 and np.array_equal(local["offset"], b["offset"])
            row = dict(period_s=p, case=case, mode=m, n=len(b))
            for k in [
                "peak_N",
                "force_integral_Ns",
                "rms_mm",
                "tip_vs_local_mm",
                "onset_ms",
                "accepted",
                "expired",
                "pending",
                "held_ms",
                "uncovered_ms",
            ]:
                row["mean_" + k] = b[k].mean()
            row.update(
                worst_N=b["peak_N"].max(),
                above_off=int((b["peak_N"] > off["peak_N"]).sum()),
                payout_laps=int((b["payout_mm"] > 0.1).sum()),
            )
            if case != "clear":
                for k in ["peak_N", "force_integral_Ns"]:
                    row["change_pct_" + k] = 100 * (b[k].mean() / local[k].mean() - 1)
                row["added_onset_ms"] = (b["onset_ms"] - local["onset_ms"]).mean()
                row["extra_rmse_mm"] = (b["rms_mm"] - local["rms_mm"]).mean()
            results.append(row)
        if case == "clear" or p == 6:
            continue
        ax = axes[int(p == 20), int(case == "distal")]
        ax.set_title(
            ("Mid-arm" if case == "middle" else "Distal") + f" contact   /   {p} s lap",
            fontsize=15,
        )
        ax.axhline(off["peak_N"].mean(), color=".45", ls="--", lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".91")
        for j, (mode, color) in enumerate(zip(modes, colors)):
            y = group[group["mode"] == mode]["peak_N"]
            ax.scatter(
                j + np.linspace(-0.18, 0.18, len(y)),
                y,
                s=14,
                color=color,
                alpha=0.65,
                edgecolor="none",
            )
            ax.plot([j - 0.22, j + 0.22], [y.mean()] * 2, color="black", lw=2)
        ax.set_xticks(range(5), labels, fontsize=10.5)
        ax.set_ylabel("Peak contact force (N)")
        ax.set_ylim((1.03, 1.79) if case == "middle" else (0.16, 0.66))
fig.suptitle(
    "How much peak force does network delay add?", fontsize=21, weight="bold", y=0.986
)
fig.text(
    0.5,
    0.923,
    "Each group shows 24 replays of the same timing trace at different offsets. Black bars mark means.",
    ha="center",
)
fig.tight_layout(rect=[0, 0.037, 1, 0.913], h_pad=1.2)
fig.text(
    0.5,
    0.02,
    "20-link simulation   /   20 Hz neural messages   /   100 Hz motor updates   /   3 ms assumed processing time",
    ha="center",
)
fig.savefig(out / "peaks.pdf")
fig.savefig(out / "peaks.png", dpi=165)
with (out / "summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=results[-1].keys())
    w.writeheader()
    w.writerows(results)
