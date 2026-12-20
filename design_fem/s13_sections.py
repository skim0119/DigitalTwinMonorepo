"""Longitudinal sections of the audited QIDI toolpaths, in build orientation."""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from s13_print import FOLDER

ink = "#17354a"
teal = "#69d6c1"
amber = "#ee9841"
muted = "#506b7e"
colors = ListedColormap(["white", ink, amber, amber, teal, ink, amber, ink])


def draw(fig, box, folder, span, height, scale):
    data = np.load(folder / "section.npz")
    u, z = data["u"], data["z"]
    ax = fig.add_axes(box)
    ax.imshow(
        data["view"],
        origin="lower",
        cmap=colors,
        vmin=0,
        vmax=7,
        interpolation="nearest",
        extent=(u[0] - 0.025, u[-1] + 0.025, z[0] - 0.06, z[-1] + 0.06),
    )
    ax.set(xlim=span, ylim=(-2, height))
    ax.axis("off")
    ax.plot(span, [0, 0], lw=0.8, color=muted)
    x = span[1] - scale - 1
    y = height * 0.88
    ax.plot([x, x + scale], [y, y], color=ink, lw=1.6)
    ax.text(
        x + scale / 2,
        y + 0.02 * height,
        f"{scale} mm",
        color=ink,
        ha="center",
        va="bottom",
        fontsize=10,
    )


def estimate(folder):
    result = json.loads((folder / "result.json").read_text())
    plate = result["sliced_plates"][0]
    assert not result["return_code"] and not plate["warning_message"]
    m = round(plate["total_predication"] / 60)
    with (folder / "plate_1.gcode").open() as f:
        weight = next(line.split()[-1] for line in f if "total filament weight" in line)
    return f"{m // 60} h {m % 60:02} min   /   {weight} g"


def plot_guides(arm):
    data = np.load(arm / "bores.npz")
    fig = plt.figure(figsize=(10, 5.9), facecolor="white")
    fig.text(
        0.5,
        0.90,
        "Six open guides at both ends",
        ha="center",
        color=ink,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.5,
        0.837,
        "QIDI toolpath sections   /   white holes for threading the tendons after printing",
        ha="center",
        color=muted,
        fontsize=11,
    )
    for x, label, caption in [
        (0.04, "base", "Base   ·   Chamber 1"),
        (0.52, "tip", "Tip   ·   Chamber 13"),
    ]:
        ax = fig.add_axes([x, 0.16, 0.44, 0.65])
        ax.imshow(
            data[label],
            origin="lower",
            cmap=colors,
            vmin=0,
            vmax=7,
            interpolation="nearest",
        )
        ax.axis("off")
        fig.text(
            x + 0.22, 0.13, caption, ha="center", color=ink, weight="bold", fontsize=13
        )
    fig.text(
        0.5,
        0.044,
        "Navy shows TPU, green shows air and orange shows support. Sections are at different scales.",
        ha="center",
        color=muted,
        fontsize=11,
    )
    fig.savefig(arm.parent / "open-guides.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig = plt.figure(figsize=(14, 8), facecolor="white")
    fig.text(
        0.045,
        0.922,
        "SpiRob S13P    /    Sliced air path",
        color=ink,
        fontsize=23,
        weight="bold",
    )
    fig.text(
        0.045,
        0.871,
        "QIDI Q1 Pro   ·   0.4 mm nozzle   ·   TPU 95A   ·   0.12 mm layers",
        color=muted,
        fontsize=13,
    )
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in [
                (ink, "TPU"),
                (teal, "Connected air"),
                (amber, "Support and brim"),
            ]
        ],
        loc="upper right",
        bbox_to_anchor=(0.97, 0.958),
        ncol=3,
        frameon=False,
        fontsize=12,
        handlelength=1,
    )
    arm = FOLDER / "q1/arm"
    plot_guides(arm)
    fig.text(
        0.045,
        0.791,
        "Full arm    /    13 chambers",
        fontsize=15,
        weight="bold",
        color=ink,
    )
    fig.text(0.956, 0.791, estimate(arm), fontsize=13, ha="right", color=muted)
    draw(fig, [0.04, 0.515, 0.92, 0.256], arm, (-6, 274), 41, 20)
    for x, name, heading, span, h, scale in [
        (0.045, "coupon", "Base test   /   Chambers 1–2", (-5, 61), 40, 5),
        (0.54, "tip", "Tip test   /   Chambers 12–13", (244, 271), 16.5, 2),
    ]:
        f = FOLDER / "q1" / name
        fig.text(x, 0.462, heading, fontsize=15, color=ink, weight="bold")
        fig.text(x, 0.426, estimate(f), fontsize=12, color=muted)
        draw(fig, [x, 0.075, 0.41, 0.34], f, span, h, scale)
    fig.text(
        0.045,
        0.039,
        "Sections through the axis at different scales. The inlet on the left is virtually plugged for the connectivity check.",
        fontsize=11,
        color=muted,
    )
    fig.savefig(FOLDER / "q1/S13P-sections.png", dpi=175)
