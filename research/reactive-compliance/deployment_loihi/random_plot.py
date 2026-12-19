"""Work, speed and force sensitivity in both placement regimes."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 12,
        "pdf.fonttype": 42,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.edgecolor": "#213e54",
        "text.color": "#132e44",
    }
)
colors = ["#905039", "#155ca8", "#047c69", "#8b469d", "#b7550d"]
names = ["Passive", "Shared E–I", "Local E–I", "Six sensory", "Trained local"]
shapes = ["o", "s", "^", "+", "D"]
fig, axes = plt.subplots(2, 3, figsize=(13.4, 7.25))
for r, (field, name) in enumerate(
    [
        ("random", "Random placement   •   72 cases"),
        ("grazing", "Shallow contacts   •   24 cases"),
    ]
):
    z = np.load("build/plot_" + field + ".npz")
    counts = z["counts"]
    ax, bx, cx = axes[r]
    for j, (color, symbol) in enumerate(zip(colors, shapes)):
        for a, key in [(ax, "work"), (bx, "speed")]:
            bins = [
                z[key][(counts >= k) & (counts < k + 4), :, j].mean() for k in [1, 5, 9]
            ]
            a.bar(np.arange(3) + (j - 2) * 0.159, bins, width=0.145, color=color)
        cx.plot(
            z["caps"],
            z["bycap"][:, :, j].mean(1),
            color=color,
            lw=1.8 if j != 3 else 1,
            ls="--" if j == 3 else "-",
            marker=symbol,
            ms=5,
            markevery=(j % 2, 2),
        )
    for a in (ax, bx):
        a.set_xticks(range(3), ["1–4", "5–8", "9–12"])
        a.set_xlabel("Spheres per layout")
        a.set_xlim(-0.53, 2.53)
    ax.set_ylabel("Positive work (mJ / sweep)")
    ax.set_ylim(0, 710)
    bx.set_ylabel("Sweeps / min")
    bx.set_ylim(0, 16 if r == 0 else 30)
    if not r:
        bx.text(
            1.52,
            3,
            "No qualifying speed\nin either group",
            ha="center",
            va="center",
            fontsize=12,
        )
    cx.axvline(0.8, color="#384957", lw=1, ls=":", zorder=0)
    cx.set_xticks([0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2])
    cx.set_xlabel("Peak force limit (N)")
    cx.set_ylabel("Sweeps / min")
    cx.set_ylim(0, 10 if r == 0 else 30)
    for col, a in enumerate([ax, bx, cx]):
        a.set_axisbelow(True)
        a.grid(axis="y", color="#e1e8eb")
        a.set_title(
            "("
            + chr(97 + r * 3 + col)
            + ")  "
            + ["Work at 6 s", "Throughput at 0.8 N", "Force sensitivity"][col],
            loc="left",
            fontweight="bold",
            fontsize=14,
            pad=8,
        )
    fig.text(0.065, 0.914 - 0.49 * r, name, fontsize=16, fontweight="bold")
fig.legend(
    [
        Line2D([], [], marker=m, color=c, lw=1.8, ls="--" if j == 3 else "-")
        for j, (m, c) in enumerate(zip(shapes, colors))
    ],
    names,
    ncol=5,
    loc="upper center",
    frameon=False,
    fontsize=13,
)
fig.subplots_adjust(
    left=0.067, right=0.99, top=0.85, bottom=0.08, wspace=0.28, hspace=0.89
)
for ext in ["pdf", "png"]:
    fig.savefig("random_comparison." + ext, dpi=200)
fig.savefig("build/plot.png", dpi=95)
