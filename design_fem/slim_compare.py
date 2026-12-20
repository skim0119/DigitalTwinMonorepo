"""Compare true axial CAD sections through the base at one common scale."""

import numpy as np
import trimesh
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from s13_slim import NAME, STOCK, FOLDER, OUT

# Midway between two guides so no section passes through a tendon hole.
angle = np.pi / 6
radial = np.array([np.cos(angle), np.sin(angle), 0])
normal = np.cross([0, 0, 1], radial)


def section(name):
    mesh = trimesh.load(OUT / (name + ".stl"))
    cut = mesh.section(plane_normal=normal, plane_origin=[0, 0, 0])
    loops = []
    for pts in cut.discrete:
        assert np.allclose(pts[0], pts[-1])
        v = np.c_[pts[:, 2], pts @ radial]
        loops.append(v)

    # The largest loop surrounds the arm. Air pockets wind in reverse.
    def area(v):
        return (v[:-1, 0] * np.diff(v[:, 1])).sum()

    loops.sort(key=lambda v: -abs(area(v)))
    paths = []
    for i, v in enumerate(loops):
        if (area(v) > 0) != (i == 0):
            v = v[::-1]
        paths.append(Path(v, closed=True))
    return Path.make_compound_path(*paths)


if __name__ == "__main__":
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.8))
    fig.subplots_adjust(left=0.21, right=0.975, top=0.87, bottom=0.065, hspace=0.08)
    ink = "#18364b"
    fig.text(
        0.033,
        0.935,
        "Cylinder sections at the same scale",
        size=20,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.033,
        0.891,
        "First 110 mm from the inlet, cut between two tendon routes",
        size=12,
        color="#527084",
    )
    for i, (file, label, note, color) in enumerate(
        [
            ("SpiRob-D20", "Early D20", "20 segments", "#8298a6"),
            (STOCK, "S13P", "13 segments", ink),
            (NAME, "S13P slim", "13 segments", "#097f78"),
        ]
    ):
        a = ax[i]
        a.add_patch(PathPatch(section(file), facecolor=color, edgecolor="none"))
        a.set(xlim=(-1, 110), ylim=(-20, 20), aspect="equal")
        a.axis("off")
        a.text(
            -0.065,
            0.53,
            label,
            transform=a.transAxes,
            ha="right",
            weight="bold",
            fontsize=14,
            color=color,
        )
        a.text(
            -0.065,
            0.38,
            note,
            transform=a.transAxes,
            ha="right",
            fontsize=11,
            color="#526f7f",
        )
        a.plot([-1, 110], [0, 0], lw=0.55, linestyle=(0, (8, 4)), color="#9eacb3")
    ax[-1].plot([99, 109], [-17, -17], color=ink, lw=1.6)
    ax[-1].text(104, -19, "10 mm", color=ink, fontsize=10, ha="center", va="top")
    fig.savefig(FOLDER / "compare.png", dpi=175)
