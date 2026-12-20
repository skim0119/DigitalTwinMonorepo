"""Meridional sections of the first D13C joint and full-arm design sheet."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from cone_stack import DRUMS, EDGES, T, HALF, ROUND, profile, root, opening
from cone_check import contact, check
from direct_check import CORD
from direct_stack import OUT, guide, taper, ANGLE

FOLDER = OUT.parent / "d13c"
FOLDER.mkdir(exist_ok=True)
INK = "#142e42"
TEAL = "#087a79"
SLATE = "#425d71"
CORAL = "#e3493a"


def draw(ax, bend):
    p = EDGES[1]
    for side, c, color in zip((-1, 1), DRUMS, ("#234862", "#386b89")):
        axis = np.exp(1j * side * bend / 2)
        _, arc = profile(p, side)
        z = side * 15
        g, d = guide(p + z)

        def paint(path, tint):
            points = axis * np.asarray(path)
            ax.fill(points.real, points.imag, facecolor=tint, edgecolor="none")

        face = side * T + 1j
        paint(
            np.r_[
                z + 1j * (g + d),
                face * opening(p, side, 1),
                side * arc[:, 1] + 1j * arc[:, 0],
                z + 1j * taper(p + z, DRUMS),
            ],
            color,
        )
        t = np.linspace(0, 1, 150)

        def diaphragm(dry):
            x, _, h = c.surface(-side, dry, t, 0).T
            return h - p + 1j * x

        wet = diaphragm(False)
        paint(
            [
                z + 1j * (g - d),
                face * opening(p, side, -1),
                face * root(p),
                diaphragm(True)[-1],
                wet[-1],
                z + 1j * c.cavity,
            ],
            color,
        )
        paint(np.r_[diaphragm(True), wet[::-1]], "#24a999")
        if bend:
            near = side * (T * opening(p, side) + 1.5)
            points = axis * np.array(
                [z + 1j * g, near + 1j * guide(p + near)[0], face * guide(p)[0]]
            )
        else:
            points = np.array([z + 1j * g, 1j * guide(p)[0]])
        # Draw the nominal cord diameter to scale in the section.
        for a, b in zip(points, points[1:]):
            normal = 1j * CORD * (b - a) / abs(b - a)
            seg = np.array([a + normal, b + normal, b - normal, a - normal])
            ax.fill(seg.real, seg.imag, color="#f69814", lw=0)
            ax.add_patch(plt.Circle((b.real, b.imag), CORD, color="#f69814", lw=0))
    if bend:
        line = contact(p) / np.cos(HALF)
        ax.plot([0, 0], line, lw=4, color=CORAL, solid_capstyle="round")
        ax.annotate(
            f"{np.ptp(line):.2f} mm",
            xy=(0, line[-1]),
            xytext=(0, 19.65),
            va="center",
            ha="center",
            color=CORAL,
            size=15,
            weight="bold",
            arrowprops=dict(arrowstyle="-", lw=1.35, color=CORAL),
        )
        ax.set(xlim=(-7.7, 7.7), ylim=(11.2, 20.6))
    else:
        for s in (-1, 1):
            y = np.array([14.75, 18.9])
            ax.plot(s * y * T, y, color=TEAL, lw=1.5, ls="--")
            ax.plot([s * 14.75 * T] * 2, y, color=SLATE, lw=1, ls=":")
            ax.text(
                s * 3.07, 18.3, "15°", size=14, color=TEAL, ha="center", weight="bold"
            )
        ax.set(xlim=(-8.7, 8.7), ylim=(9.6, 20.22))
    ax.set_aspect("equal")
    ax.axis("off")


def label(x, y, s, size=14, color=INK):
    fig.text(
        x, y, s, size=size, color=color, weight="bold" if color != SLATE else "normal"
    )


def photo(name, rect):
    ax = fig.add_axes(rect)
    ax.imshow(plt.imread(FOLDER / (name + ".png")))
    ax.axis("off")


if __name__ == "__main__":
    fig = plt.figure(figsize=(13, 5.4))
    label(0.04, 0.883, "D13C    /    First joint through the inner tendon guide", 22)
    label(0.04, 0.776, "Straight    ·    Two conical faces", 16, TEAL)
    label(0.525, 0.776, "30° bend    ·    Outer contact line", 16, TEAL)
    draw(fig.add_axes([0.04, 0.13, 0.433, 0.62]), 0)
    draw(fig.add_axes([0.525, 0.13, 0.433, 0.62]), ANGLE)
    label(
        0.04,
        0.05,
        f"Outer edge radius {ROUND:.2f} mm     /     Orange shows the tendon     /     Red marks the shared profile beyond the bore",
        13,
        SLATE,
    )
    fig.savefig(FOLDER / "joint.png", dpi=180)
    fig = plt.figure(figsize=(13, 11.5))
    label(0.045, 0.936, "SpiRob D13C", 28)
    label(0.352, 0.941, "15° conical faces    /    30° joint stops", 19, TEAL)
    label(
        0.045,
        0.891,
        "268.30 mm resting length     •     13 chambers     •     26 diaphragms     •     6 tendon paths",
        15,
        SLATE,
    )
    photo("straight", [0.02, 0.68, 0.96, 0.2])
    label(0.045, 0.63, "One full turn at zero extension", 16)
    photo("curl", [0.028, 0.059, 0.405, 0.54])
    label(0.481, 0.63, "Air passage and opposed membranes", 16)
    photo("section", [0.47, 0.34, 0.50, 0.27])
    photo("joint", [0.455, 0.056, 0.535, 0.27])
    label(
        0.045,
        0.025,
        f"Rigid geometry only     /     Minimum fold clearance to the joint bisector is {check()[:, -1].min():.3f} mm. Check tolerances before printing.",
        13,
        SLATE,
    )
    fig.savefig(FOLDER / "overview.png", dpi=175)
