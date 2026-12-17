"""Trial-by-trial comparison with equal axes in each column."""

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from figures import plt, ink, teal, rust, gold, slate, Line2D, style
from summary import inputs
from recordings import GRID

METHODS = [
    ("observer", "Observer", teal, "--"),
    ("visible", "Shape reset", rust, ":"),
    ("fixed_anchored", "Shifted fixed model", gold, "-."),
    ("truth", "Measured", ink, "-"),
]


def page(doc, data, z, names, page_no):
    fig = plt.figure(figsize=(11, 8.5))
    run, block, _ = names[0].split("_")
    fig.text(
        0.05, 0.935, f"Recording {run}   /   Block {block[1]}", weight="bold", size=17
    )
    fig.text(
        0.95,
        0.94,
        f"TIP FORECASTS     {page_no} / 5",
        ha="right",
        color=slate,
        weight="bold",
        size=9,
    )
    fig.text(
        0.05,
        0.899,
        "The measured starting tip defines zero for every trace. Shading marks the six-second return to preload.",
        size=10,
    )
    fig.legend(
        [
            Line2D([], [], color=c, ls=ls, lw=1.6)
            for name, title, c, ls in reversed(METHODS)
        ],
        [title for name, title, c, ls in reversed(METHODS)],
        ncol=4,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.04, 0.89),
    )
    headings = ["Preparation", "Tip x (mm)", "Tip y (mm)", "Tip z (mm)", "3D RMS (mm)"]
    for j, (x, label) in enumerate(zip([0.05, 0.294, 0.497, 0.70, 0.876], headings)):
        fig.text(x, 0.812, label, ha="center" if j else "left", weight="bold")
    for i, k in enumerate(names):
        y = 0.635 - i * 0.173
        h = k[-2]
        fig.text(
            0.05,
            y + 0.101,
            "Left bend" if h == "L" else "Right bend",
            weight="bold",
            size=10.5,
        )
        fig.text(0.05, y + 0.074, "M0 to M5" if k[-1] == "X" else "M5 to M0", size=9)
        fig.text(0.05, y + 0.034, f"{len(z[k + '_tip'])} frames", size=8.8, color=slate)
        fig.text(
            0.05,
            y + 0.011,
            f"Start x  {z[k + '_start'][2, 0]:.1f} mm",
            size=8.8,
            color=slate,
        )
        for j, lim in enumerate([(-6, 5), (-9, 9), (-1, 1)]):
            ax = fig.add_axes([0.208 + j * 0.203, y, 0.171, 0.128])
            ax.axvspan(7.7, 13.7, color="#eff3f6")
            ax.axhline(0, lw=0.6, color="#b4c3cc")
            ax.grid(axis="y", alpha=0.6)
            for name, title, c, ls in METHODS:
                if name == "truth":
                    x = z[k + "_sample_s"]
                    val = z[k + "_tip"][:, j]
                else:
                    x = GRID
                    val = z[k + "_" + name][:, j]
                v = val - z[k + "_start"][2, j]
                ax.plot(x, v, color=c, ls=ls, lw=0.72 if name == "truth" else 1.2)
                assert v.min() >= lim[0] and v.max() <= lim[1], (k, j, v.min(), v.max())
            ax.set(
                xlim=(0, 13.7),
                ylim=lim,
                xticks=[0, 4, 8, 12],
                yticks=[[-4, 0, 4], [-6, 0, 6], [-1, 0, 1]][j],
            )
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=8.5, labelbottom=i == len(names) - 1)
        for j, (name, title, c, ls) in enumerate(METHODS[:-1]):
            yt = y + 0.097 - j * 0.038
            fig.text(0.817, yt, ["Observer", "Reset", "Shift"][j], size=8.7, color=c)
            fig.text(
                0.944,
                yt,
                f"{float(data[k][name]['rms_mm']):.2f}",
                ha="right",
                size=9.5,
                color=c,
                weight="bold",
            )
    fig.text(
        0.5,
        0.635 - (len(names) - 1) * 0.173 - 0.055,
        "Seconds from reversal onset",
        ha="center",
        size=9.5,
    )
    if len(names) < 4:
        fig.text(
            0.05,
            0.15,
            "The fourth trial stopped during a tracking gap. The next recording repeats this block.",
            size=10,
            weight="bold",
        )
        fig.text(
            0.05,
            0.119,
            "These three trials enter the 19-trial analysis. The balanced set uses only the four complete blocks.",
            size=9.5,
        )
    fig.text(
        0.05,
        0.024,
        "Measured traces use fresh frames. The predictor receives the planned commands and no post-onset observations.",
        color=slate,
        size=8.8,
    )
    doc.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    style()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
    z = np.load("predictions.npz")
    data = inputs()
    with PdfPages("trials.pdf") as doc:
        for n, b in enumerate(dict.fromkeys(k[:4] for k in data), 1):
            page(doc, data, z, [k for k in data if k[:4] == b], n)
