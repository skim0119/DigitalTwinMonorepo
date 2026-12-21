"""Cross-section of the separate four-link print and a uniform-curl clearance view."""

import numpy as np
import trimesh as tm
import shapely as sh
from shapely.plotting import plot_polygon
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from hollow20 import OUT, ROOT, NAME, BODIES, EDGES, BASE, GUIDE_EXTRA, guide
from hollow_check import envelopes, interference, first_overlap

INK = "#15364c"
TEAL = "#61d7c2"
GRAY = "#546e82"
BLUE = "#25668a"
GOLD = "#d36b29"


def patch(ax, p, color):
    plot_polygon(p, ax=ax, add_points=False, facecolor=color, edgecolor="none")


def stock():
    body = [(0, BASE), *[pair for row in BODIES[:4] for pair in row]]
    d, a = BODIES[3][3], BODIES[4][0]
    end = EDGES[4]
    body.append((end, np.interp(end, [d[0], a[0]], [d[1], a[1]])))
    poly = sh.Polygon(body + [(z, -r) for z, r in body[::-1]])
    for s in [-1, 1]:
        v = []
        for z, edge in [(0, -1), (end, -1), (end, 1), (0, 1)]:
            g, r = guide(z)
            v.append((z, s * (g + edge * (r + GUIDE_EXTRA))))
        poly = poly.difference(sh.Polygon(v))
    return poly


def cross_section():
    m = tm.load(OUT / (NAME + "-1-4-hose.stl"))
    cut = m.section([0, 1, 0], [0, 0, 0])
    plastic = sh.union_all([sh.Polygon(row[:, [2, 0]]) for row in cut.discrete])
    # A temporary cap isolates the pressure-side void for coloring.
    capped = plastic.union(sh.box(-9.05, -0.9, -8.99, 0.9))
    (air,) = [sh.Polygon(hole) for p in sh.get_parts(capped) for hole in p.interiors]
    assert air.bounds[2] > EDGES[3]
    fig = plt.figure(figsize=(12, 6.05), facecolor="white")
    fig.text(0.045, 0.92, "Original SpiRob", color=INK, size=16, weight="bold")
    fig.text(0.315, 0.92, "Two diaphragms per link", color=INK, size=16, weight="bold")
    fig.text(0.045, 0.865, "First link before hollowing", color=GRAY, size=11)
    fig.text(
        0.315,
        0.865,
        "Section through the hose inlet and two of the six tendon paths",
        color=GRAY,
        size=11,
    )
    left = fig.add_axes([0.035, 0.135, 0.24, 0.68])
    right = fig.add_axes([0.30, 0.135, 0.68, 0.68])
    for ax, limits in [(left, (-5, 26.1)), (right, (-10, 79.25))]:
        ax.set(xlim=limits, ylim=(-20.5, 24), aspect="equal")
        ax.axis("off")
    patch(left, stock().intersection(sh.box(-1, -20, EDGES[1], 20)), INK)
    patch(right, air, TEAL)
    patch(right, plastic, INK)
    for i in range(4):
        x = (EDGES[i] + EDGES[i + 1]) / 2
        right.text(
            x, 20.8, f"L{i + 1}", ha="center", color=GRAY, weight="bold", size=11
        )
    left.text(10.5, 20.8, "L1", ha="center", color=GRAY, weight="bold", size=11)
    for ax in [left, right]:
        ax.plot([7.5, 12.5], [-19.8, -19.8], lw=2, color=INK)
        ax.text(13.7, -19.8, "5 mm", va="center", size=9, color=GRAY)
    fig.legend(
        handles=[
            Patch(color=INK, label="TPU"),
            Patch(color=TEAL, label="Connected air chamber"),
            Patch(facecolor="white", edgecolor=GRAY, label="Open recesses and guides"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.savefig(ROOT / "section.png", dpi=185)
    plt.close(fig)


def curl():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.8))
    angle, _ = first_overlap()
    for ax, turn in zip(axes, [22, 30]):
        polys = envelopes(turn)
        for shape in polys:
            patch(ax, shape, BLUE)
        for i, j in interference(turn):
            patch(ax, polys[i - 1].intersection(polys[j - 1]), GOLD)
        ax.set_aspect("equal")
        ax.autoscale()
        ax.axis("off")
        ax.set_title(f"{turn}° per joint", color=INK, size=15, weight="bold")
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.15, top=0.89)
    fig.text(
        0.5,
        0.058,
        f"Rigid drum envelopes first overlap near {angle:.1f}° per joint in uniform planar curl. Orange marks overlap.",
        ha="center",
        size=11,
        color=GRAY,
    )
    fig.savefig(ROOT / "curl.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    cross_section()
    curl()
