"""Average responses across layouts and one layout's measured weight trajectory."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from relocation_stats import get, pair

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 11,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
    }
)
fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
fig.subplots_adjust(
    left=0.06, right=0.975, bottom=0.14, top=0.86, hspace=0.49, wspace=0.27
)
colors = ["#ae4936", "#225da0", "#6743a4", "#007366"]
for j, (task, title) in enumerate(
    zip(
        ("move", "three", "pair"),
        (
            "A   Sphere moves from A to B",
            "B   Three separated spheres",
            "C   Two overlapping encounters",
        ),
    )
):
    ax = axes[0, j]
    for m, name, color in zip(
        ["passive", "fixed", "original", "forget"],
        ["Passive", "Fixed reflex", "Original learning", "Local forgetting"],
        colors,
    ):
        y = pair(m) if task == "pair" else get(task, m)
        t = np.arange(1, y.shape[1] + 1)
        ax.plot(
            t,
            y.mean(0),
            color=color,
            label=name,
            lw=1.7,
            marker="o" if m == "forget" else None,
            ms=4,
            ls="--" if m == "original" else "-",
        )
    ax.set(
        xlabel="Lap",
        xticks=t,
        xlim=(0.8, len(t) + 0.2),
        ylim=(0, 0.36 if not j else 1.06),
    )
    if not j:
        ax.axvline(6.5, color="#a66619", ls=":")
        ax.set_ylabel("Mean impulse (N·s)")
    ax.set_title(title, loc="left", fontweight="bold")
fig.legend(
    *axes[0, 0].get_legend_handles_labels(),
    ncol=4,
    loc="upper center",
    frameon=False,
    fontsize=13,
)
ax = axes[1, 0]
for m, c in zip(["original", "forget"], colors[2:]):
    ax.plot(
        np.arange(7, 15), get("move", m, "tip_gap")[:, 6:].mean(0), "o-", color=c, ms=4
    )
ax.set(
    xlabel="Lap after relocation (absolute index)",
    ylabel="Mean XY difference (mm RMS)",
    xticks=np.arange(7, 15),
    ylim=(0, 4),
)
ax.set_title("D   Residual effect of A vs. B alone", loc="left", fontweight="bold")
cmap = LinearSegmentedColormap.from_list("weight", [colors[2], "#f6f7f9", colors[3]])
for ax, m, title in zip(
    axes[1, 1:],
    ["original", "forget"],
    ["E   Original weights, example 1", "F   Local forgetting, example 1"],
):
    w = np.load("build/move_" + m + ".npz")["weights"][:, -1]
    image = ax.imshow(
        w,
        cmap=cmap,
        vmin=-120,
        vmax=120,
        aspect="auto",
        interpolation="nearest",
        extent=(0, 6, 14.5, 0.5),
    )
    ax.axhline(6.5, color="#a66619", ls="--")
    ax.set(xlabel="Movement phase (s)", ylabel="Lap", yticks=[1, 3, 5, 7, 9, 11, 13])
    ax.set_title(title, loc="left", fontweight="bold")
fig.colorbar(
    image,
    cax=fig.add_axes([0.50, 0.042, 0.36, 0.019]),
    orientation="horizontal",
    ticks=[-120, -60, 0, 60, 120],
)
fig.text(0.46, 0.045, "Weight", ha="right")
fig.savefig("relocation.png", dpi=165)
fig.savefig("relocation.pdf")
