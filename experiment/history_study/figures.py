"""Paper strip, forecast overlays and trial-level error comparison."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager

from recordings import read, trials, GRID
from summary import inputs, cohorts

ink = "#16334e"
teal = "#00776f"
rust = "#bc451b"
slate = "#657889"
gold = "#9a6700"
grid = "#d8e0e6"
colors = {"R": teal, "L": rust}


def style():
    for file in Path("/System/Library/Fonts/Supplemental").glob("Times New Roman*.ttf"):
        font_manager.fontManager.addfont(str(file))
    plt.rcParams.update(
        {
            "font.family": ["serif"],
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.65,
            "axes.labelpad": 2,
            "axes.titleweight": "bold",
            "axes.titlesize": 9,
            "axes.edgecolor": ink,
            "axes.labelcolor": ink,
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "axes.axisbelow": True,
            "grid.color": grid,
            "grid.linewidth": 0.45,
        }
    )


def paper(data, g, z):
    fig = plt.figure(figsize=(7.05, 1.63))
    a, b, c = [
        fig.add_axes([x, 0.24, w, 0.59])
        for x, w in [(0.065, 0.211), (0.353, 0.234), (0.737, 0.241)]
    ]
    a.set_title("(a)   Preparation")
    a.set(
        xlim=(-10.9, 0),
        xticks=[-10, -6, 0],
        yticks=[-30, -20, -10, 0],
        ylim=(-34, 7),
        xlabel="Time to reversal (s)",
        ylabel="Tip x (mm)",
    )
    a.axvspan(-6, 0, color="#eef2f5")
    a.axvline(-6, color=slate, lw=0.6, ls=":")
    for file in sorted(Path("raw").glob("transfer-collect*.jsonl")):
        d = read(file)
        for v in trials(d):
            ix = (d.pt > d.t[v.i]) & (d.pt <= v.end)
            a.plot(
                d.pt[ix] - v.end,
                d.p[ix, 2, 0],
                lw=0.48,
                color=colors[v.cond[0]],
                alpha=0.72,
            )
    a.text(-3, -15, "Preload", ha="center", size=7.5)
    a.text(-1.45, -9, "R", color=teal, fontweight="bold")
    a.text(-1.45, -31, "L", color=rust, fontweight="bold")
    b.set_title("(b)   Reversal and return")
    b.set(
        xlim=(0, 13.7),
        xticks=[0, 4, 8, 12],
        ylim=(-5, 4.1),
        yticks=[-4, -2, 0, 2, 4],
        xlabel="Time from onset (s)",
        ylabel="Change in x (mm)",
    )
    b.axvspan(7.7, 13.7, color="#eef2f5")
    for label in "RL":
        for key, ls in [("truth", "-"), ("observer", "--")]:
            traces = np.array(
                [z[k + "_" + key][:, 0] for k in g["all"] if k[-2] == label]
            )
            traces -= traces[:, 0, None].copy()
            b.plot(GRID, traces.mean(0), color=colors[label], lw=1.15, ls=ls)
    b.grid(axis="y")
    c.set_title("(c)   Twelve repeats", x=0.34)
    c.set(
        xlim=(0, 4.45),
        xticks=[0, 1, 2, 3, 4],
        ylim=(-0.55, 3.55),
        xlabel="3D tip RMS error (mm)",
    )
    c.set_yticks([3, 2, 1, 0], ["Reset", "Shift", "Observer", "Previous"])
    c.tick_params(axis="y", length=0)
    c.grid(axis="x")
    for i, m in enumerate(["visible", "fixed_anchored", "observer", "same_prep"]):
        x = np.array([float(data[k][m]["rms_mm"]) for k in g["later"]])
        c.scatter(
            np.sort(x),
            3 - i + np.linspace(-0.14, 0.14, len(x)),
            s=4,
            fc="#8ca0ad",
            ec="none",
        )
        c.scatter(
            [x.mean()], [3 - i], s=18, fc=ink, marker="D", ec="white", lw=0.4, zorder=4
        )
    fig.savefig("transfer.pdf")
    fig.savefig("transfer.png", dpi=210)
    plt.close(fig)


def overlay(g, z):
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10}
    )
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), sharex=True, sharey="row")
    fig.subplots_adjust(
        top=0.725, bottom=0.16, left=0.078, right=0.979, wspace=0.09, hspace=0.18
    )
    fig.text(
        0.05, 0.925, "A reversal after two different bends", weight="bold", size=18
    )
    fig.text(
        0.05,
        0.877,
        "Base-relative tip displacement in the 16 balanced trials. Each panel averages four trials. Shading marks the return to preload.",
        size=10,
    )
    for j, cond in enumerate(["LX", "RX", "LY", "RY"]):
        h, r = cond
        keys = [k for k in g["balanced"] if k.endswith(cond)]
        for i in (0, 1):
            a = axes[i, j]
            a.axvspan(7.7, 13.7, color="#f0f3f5")
            a.axhline(0, color="#a1acb3", lw=0.6)
            a.grid(axis="y")
            for name, c, ls, lw in [
                ("visible", rust, ":", 1.6),
                ("fixed_anchored", gold, "-.", 1.25),
                ("observer", teal, "--", 1.7),
                ("truth", ink, "-", 1.9),
            ]:
                # Subtract the same measured starting position from every prediction.
                v = np.array(
                    [z[k + "_" + name][:, i] - z[k + "_start"][2, i] for k in keys]
                )
                if name == "truth":
                    a.plot(GRID, v.T, color=ink, lw=0.65, alpha=0.28)
                a.plot(GRID, v.mean(0), color=c, ls=ls, lw=lw)
            a.set(
                xlim=(0, 13.7),
                xticks=[0, 4, 8, 12],
                ylim=((-6, 5) if i == 0 else (-9, 9)),
            )
            if not j:
                a.set_ylabel("Tip " + "xy"[i] + " (mm)")
            if not i:
                a.set_title(
                    ("Left" if h == "L" else "Right")
                    + " bend  ·  "
                    + ("M0 to M5" if r == "X" else "M5 to M0"),
                    pad=9,
                )
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
    fig.legend(
        [
            Line2D([], [], color=c, ls=s, lw=w)
            for c, s, w in [
                (ink, "-", 2),
                (ink, "-", 0.6),
                (teal, "--", 1.8),
                (rust, ":", 1.8),
                (gold, "-.", 1.4),
            ]
        ],
        [
            "Measured mean",
            "Measured trials",
            "Observer",
            "Shape reset",
            "Shifted fixed model",
        ],
        ncol=5,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.039, 0.862),
    )
    fig.text(0.52, 0.082, "Seconds from reversal onset", ha="center", size=10)
    fig.text(
        0.05,
        0.025,
        "All curves use the measured start as zero. The observer can have an initial offset. Errors are scored in 3D, including the unplotted z coordinate.",
        size=8.8,
        color=slate,
    )
    fig.savefig("overlay.pdf")
    fig.savefig("overlay.png", dpi=165)
    plt.close(fig)


def distribution(data, g):
    methods = [
        ("fixed", "Fixed model"),
        ("hold", "Stationary tip"),
        ("visible", "Shape reset"),
        ("pooled", "Pooled repeats"),
        ("mean_bias", "Mean correction"),
        ("fixed_anchored", "Shifted fixed model"),
        ("observer", "Observer"),
        ("same_prep", "Same preparation"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 5.65), sharey=True)
    fig.subplots_adjust(left=0.207, right=0.963, bottom=0.185, top=0.737, wspace=0.22)
    fig.text(0.042, 0.915, "What improves the tip forecast?", size=18, weight="bold")
    fig.text(
        0.042,
        0.857,
        "The same 12 trials from blocks 2–4 appear in both panels. Small points show individual trials. Diamonds mark means.",
        size=10,
    )
    for i, ax in enumerate(axes):
        ax.set_title(
            ["Full 13.7 s forecast", "Final 2 s at preload"][i],
            pad=10,
            loc="left",
            size=11,
        )
        ax.set_xlim(0, 17.6)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_yticks(range(8), [label for _, label in methods])
        ax.set_ylim(7.6, -0.6)
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0, pad=8)
        ax.set_xlabel("3D tip RMS error (mm)", labelpad=6)
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        for j, (name, _) in enumerate(methods):
            col = teal if name == "observer" else ink
            if name == "observer":
                ax.axhspan(j - 0.48, j + 0.48, color="#e7f3f0", zorder=-4)
            v = np.array(
                [
                    float(data[k][name]["last2_mm" if i else "rms_mm"])
                    for k in g["later"]
                ]
            )
            ax.scatter(
                np.sort(v),
                j + np.linspace(-0.15, 0.15, len(v)),
                s=16,
                fc=col,
                alpha=0.38,
                ec="none",
            )
            ax.scatter(
                [v.mean()], [j], s=34, marker="D", fc=col, ec="white", lw=0.6, zorder=3
            )
            ax.text(
                17.4,
                j,
                f"{v.mean():.2f}",
                color=col,
                ha="right",
                va="center",
                weight="bold",
                size=9.4,
            )
    fig.text(
        0.042,
        0.048,
        "The observer with plastic flow disabled produced identical forecasts. Repeats come from a single arm and are statistically dependent.",
        size=9.2,
        color=slate,
    )
    fig.savefig("errors.pdf")
    fig.savefig("errors.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    style()
    data = inputs()
    g = cohorts(data)
    paper(data, g, np.load("predictions.npz"))
    overlay(g, np.load("predictions.npz"))
    distribution(data, g)
