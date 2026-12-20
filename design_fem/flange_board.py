"""Compose the full-arm design sheet from the D13 renders and stop geometry."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from direct_stack import ANGLE, LENGTH, guide, taper
from flange_view import FOLDER, FACES
from flange_stack import DRUMS, EDGES
from flange_check import bounds

INK = "#132e43"
SLATE = "#486070"
TEAL = "#007969"
fig = plt.figure(figsize=(14, 12), facecolor="white")


def label(x, y, s, size=13, color=SLATE, bold=False):
    fig.text(x, y, s, fontsize=size, color=color, weight="bold" if bold else "normal")


def picture(name, rect):
    ax = fig.add_axes(rect)
    ax.imshow(plt.imread(FOLDER / (name + ".png")))
    ax.axis("off")


def stop(ax):
    # Meridional section at the innermost guide of the first joint.
    pivot = EDGES[1]
    a, b = FACES[0, 1], FACES[1, 0]
    contact = a - pivot + 1j * taper(b, DRUMS)
    tendon = []
    for i, z in enumerate((np.array([a - 10, a]), np.array([b, b + 10]))):
        axis = np.exp(1j * i * ANGLE)
        g, d = guide(z)

        def line(r):
            return axis * (z - pivot + 1j * r) - contact

        for low, high in [
            (g + d, taper(z, DRUMS)),
            (np.full(2, DRUMS[i].cavity), g - d),
        ]:
            poly = np.r_[line(low), line(high)[::-1]]
            ax.fill(poly.real, poly.imag, color=["#2e5772", "#407493"][i])
        tendon.extend(line(g))
    ax.plot(np.real(tendon), np.imag(tendon), color="#f58b14", lw=4)
    ax.scatter([0], [0], s=75, c="#e64537", edgecolor="white", zorder=5)
    ax.annotate(
        "Flange contact",
        xy=(0, 0),
        xytext=(-6.8, 2.55),
        color=INK,
        fontsize=13,
        weight="bold",
        arrowprops=dict(arrowstyle="-", color="#e64537", lw=1.5, shrinkB=5),
    )
    ax.set(xlim=(-7, 7), ylim=(-4.65, 3.3), aspect="equal")
    ax.axis("off")


cover = sum(2 * c.half for c in DRUMS) / LENGTH
gap = bounds(DRUMS, EDGES)[:, 2].min()
label(0.045, 0.939, "SpiRob D13", 29, INK, True)
label(
    0.295,
    0.944,
    "13 tapered chambers     /     26 diaphragms     /     6 tendons",
    17,
    TEAL,
    True,
)
label(
    0.046,
    0.901,
    f"Length {LENGTH:.2f} mm      •      Base radius 18.18 mm      •      Tip radius 6.72 mm      •      Chambers cover {cover:.1%} of the length",
    14,
)
picture("straight", [0.025, 0.69, 0.95, 0.198])
label(0.047, 0.644, "Full curl at zero extension", 18, INK, True)
label(0.047, 0.612, "12 joints × 30° give one complete turn.", 13)
picture("curl", [0.034, 0.076, 0.419, 0.525])
label(0.505, 0.644, "Inside the first two chambers", 18, INK, True)
label(0.505, 0.612, "Teal membranes share a central air passage.", 13)
picture("section", [0.50, 0.342, 0.46, 0.255])
label(0.505, 0.30, "First joint at 30°", 18, INK, True)
label(0.505, 0.271, "The smaller rim seats outside the tendon hole.", 13)
stop(fig.add_axes([0.504, 0.061, 0.45, 0.19]))
label(
    0.047,
    0.029,
    f"Prescribed planar curl   /   Nonadjacent chambers stay at least {gap:.2f} mm apart in the rigid geometry.",
    13,
    TEAL,
    True,
)
fig.savefig(FOLDER / "overview.png", dpi=165)
