"""Static full-arm views and the geometric construction of the S13 stops."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from direct_stack import ANGLE, OUT, guide, taper
from direct_check import CORD
from spiral_stack import (
    DIRECTION,
    DISTAL,
    DRUMS,
    EDGES,
    MID,
    PROXIMAL,
    Q,
    VERTICES,
    angle,
    opening,
    profile,
    relief,
    root,
)

FOLDER = OUT.parent / "s13"
INK = "#142f44"
SLATE = "#466075"
TEAL = "#007970"
ORANGE = "#ee8a12"


def label(fig, x, y, s, size=14, color=INK):
    fig.text(
        x, y, s, size=size, color=color, weight="normal" if color == SLATE else "bold"
    )


def photo(fig, name, rect):
    ax = fig.add_axes(rect)
    ax.imshow(plt.imread(FOLDER / (name + ".png")))
    ax.axis("off")


def section(ax):
    """True-scale cut through the first pair of guide holes, local z and r."""
    p = EDGES[1]
    for side, c, color in zip((-1, 1), DRUMS, ("#28516a", "#356b89")):
        face = side * np.tan(angle(side)) + 1j
        _, arc = profile(p, side)
        z = side * 12
        g, d = guide(p + z)

        def paint(v, tint=color):
            ax.fill(np.real(v), np.imag(v), facecolor=tint, edgecolor="none")

        paint(
            np.r_[
                z + 1j * (g + d),
                face * opening(p, side, 1),
                side * arc[:, 1] + 1j * arc[:, 0],
                z + 1j * taper(p + z, DRUMS),
            ]
        )
        t = np.linspace(0, 1, 100)

        def diaphragm(dry):
            x, _, h = c.surface(-side, dry, t, 0).T
            return h - p + 1j * x

        wet = diaphragm(False)
        dry = diaphragm(True)
        blend = [face * root(p, side)]
        if side < 0:
            u = 1 - t
            x, y = (np.c_[u**3, 3 * u * u * t, 3 * u * t * t, t**3] @ relief(c, p)).T
            blend = (-y + 1j * x)[::-1]
        paint(
            np.r_[
                z + 1j * (g - d),
                face * opening(p, side, -1),
                blend,
                dry[-1],
                wet[-1],
                z + 1j * c.cavity,
            ]
        )
        paint(np.r_[dry, wet[::-1]], "#23a695")
        r = np.array([opening(p, side, 1), 21.5])
        ax.plot((face * r).real, r, color=TEAL, ls="--", lw=1.5)
        ax.plot([face.real * r[0]] * 2, r, ":", color=SLATE, lw=1.25)
    x = np.array([-12, 12])
    ax.fill_between(
        x, guide(p + x)[0] - CORD, guide(p + x)[0] + CORD, color=ORANGE, lw=0
    )
    for at, a, side in [(-5.6, DISTAL, "Tip face"), (3.8, PROXIMAL, "Base face")]:
        ax.text(at, 20.9, side, ha="center", fontsize=13, color=SLATE)
        ax.text(
            at,
            19.2,
            f"{np.degrees(a):.2f}°",
            ha="center",
            weight="bold",
            fontsize=17,
            color=TEAL,
        )
    ax.set(xlim=(-9, 11), ylim=(11, 22.1), aspect="equal")
    ax.axis("off")


def construction():
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_axes([0.04, 0.07, 0.92, 0.8])
    ax.set_aspect("equal")
    ax.axis("off")
    label(fig, 0.045, 0.927, "How the 12 joints follow the spiral", 23)
    label(
        fig,
        0.045,
        0.878,
        "Each contact line points toward the spiral pole.",
        15,
        SLATE,
    )
    # Align the folded geometry with the side view of the full arm.
    turn = 1 / DIRECTION[0]
    vertices = VERTICES * turn
    for j, v in enumerate(vertices[1:-1], 1):
        ax.plot([0, v.real], [0, v.imag], lw=1, ls=(0, (4, 3)), color="#84aea8")
        ax.text(
            (v * 0.59).real,
            (v * 0.59).imag,
            str(j),
            ha="center",
            va="center",
            bbox=dict(fc="white", ec="none", pad=1.3),
            color=TEAL,
            size=11,
        )
    for j, c in enumerate(DRUMS):
        path = []
        for side, k in [(1, j), (-1, j + 1)]:
            if k in (0, len(DRUMS)):
                edge = turn * (MID[j] + DIRECTION[j] * 1j * c.radius)
            else:
                r, d = profile(EDGES[k], side)[1][0]
                edge = turn * (VERTICES[k] + DIRECTION[j] * (side * d + 1j * r))
            path.append(edge)
        axis = turn * DIRECTION[j]
        origin = vertices[j]
        # Reflect the inward profile about the chord.
        inner = np.array(path)
        outer = origin + axis * np.conj((inner - origin) / axis)
        poly = np.r_[inner, outer[::-1]]
        ax.fill(poly.real, poly.imag, color="#dbe7ef", ec="#597f97", lw=1)
        for k in (0, 1):
            if j + k in (0, len(DRUMS)):
                continue
            v = vertices[j + k]
            ax.plot([inner[k].real, v.real], [inner[k].imag, v.imag], color=TEAL, lw=2)
    u = np.linspace(0.5, len(DRUMS) - 0.5, 400)
    curve = vertices[0] * (Q**u) * np.exp(1j * u * ANGLE)
    ax.plot(curve.real, curve.imag, "--", color=ORANGE, lw=1.8)
    line = np.r_[MID[0] * turn, vertices[1:-1], MID[-1] * turn]
    ax.plot(line.real, line.imag, "-", lw=1.4, color=INK)
    ax.scatter(vertices[1:-1].real, vertices[1:-1].imag, s=39, c=INK, zorder=4)
    ax.scatter([0], [0], marker="+", s=100, lw=2, color=TEAL)
    ax.margins(0.025)
    label(fig, 0.075, 0.047, "Logarithmic spiral", 13, ORANGE)
    label(fig, 0.373, 0.047, "Centerline chords", 13)
    label(fig, 0.68, 0.047, "Joint rays", 13, TEAL)
    fig.savefig(FOLDER / "construction.png", dpi=155)


def overview():
    fig = plt.figure(figsize=(14, 12))
    label(fig, 0.043, 0.94, "SpiRob S13", 28)
    label(
        fig,
        0.306,
        0.944,
        "13 chambers    /    26 diaphragms    /    6 bending tendons",
        17,
        TEAL,
    )
    label(
        fig,
        0.045,
        0.897,
        "Straight length 268.30 mm     •     Base radius 18.18 mm     •     Tip radius 6.72 mm",
        15,
        SLATE,
    )
    photo(fig, "straight", [0.023, 0.686, 0.956, 0.202])
    label(fig, 0.045, 0.638, "One full turn at zero extension", 17)
    label(fig, 0.045, 0.605, "12 joints at 30° each", 14, SLATE)
    photo(fig, "curl", [0.025, 0.064, 0.462, 0.53])
    label(fig, 0.513, 0.638, "Inside the base chambers", 17)
    label(fig, 0.513, 0.605, "Two wavy membranes per chamber", 14, SLATE)
    photo(fig, "section", [0.505, 0.339, 0.465, 0.25])
    label(fig, 0.513, 0.296, "First joint, straight", 17)
    section(fig.add_axes([0.518, 0.066, 0.43, 0.211]))
    label(
        fig,
        0.045,
        0.026,
        "Geometric curl with fixed link lengths. Face angles are measured from the transverse plane.",
        13,
        SLATE,
    )
    fig.savefig(FOLDER / "overview.png", dpi=180)


if __name__ == "__main__":
    overview()
    construction()
