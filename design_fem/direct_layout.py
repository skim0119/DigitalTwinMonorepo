"""Design overview and nominal bend geometry for the straight stack."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from direct_stack import OUT, CELLS, ANGLE, guide

ink = "#142e42"
teal = "#008671"
navy = "#234c65"
amber = "#e68914"
plt.rcParams.update({"text.color": ink, "font.size": 12})
fig = plt.figure(figsize=(14, 9), facecolor="white")


def image(name, rect):
    ax = fig.add_axes(rect)
    ax.imshow(plt.imread(OUT / (name + ".png")))
    ax.axis("off")


fig.text(0.045, 0.917, "SpiRob D20", size=27, weight="bold")
fig.text(0.275, 0.922, "20 chambers   /   40 diaphragms   /   6 tendon paths", size=17)
fig.text(
    0.045,
    0.865,
    "30° spiral spacing     •     268.30 mm resting length     •     18.18 mm base radius     •     6.72 mm tip radius",
    size=14,
)
image("straight", [0.04, 0.555, 0.92, 0.275])
image("outside", [0.04, 0.135, 0.45, 0.413])
image("detail", [0.51, 0.135, 0.45, 0.413])
fig.text(0.045, 0.094, "Bending tendons", size=15, weight="bold")
fig.text(0.045, 0.056, "Six dry guides pass through each chamber rim.", size=13)
fig.text(0.515, 0.094, "Pneumatic path", size=15, weight="bold")
fig.text(0.515, 0.056, "Hollow necks feed opposed membranes, offset by 45°.", size=13)
fig.savefig(OUT / "overview.png", dpi=165)
fig = plt.figure(figsize=(13, 7))
fig.text(0.05, 0.91, "How the stack bends", size=22, weight="bold")
fig.text(
    0.05,
    0.843,
    "Section through the first two chambers and one opposing tendon pair. Both views use the resting membrane geometry.",
    size=13,
)
for j, bend in enumerate([0, ANGLE]):
    ax = fig.add_axes([0.03 + 0.48 * j, 0.14, 0.46, 0.62])
    ax.set(xlim=(-27, 27), ylim=(-24, 28), aspect="equal")
    ax.axis("off")
    c1, c2 = CELLS[:2]
    pivot = c1.station + (c2.station - c1.station) * c1.radius / (c1.radius + c2.radius)
    for side in [-1, 1]:
        cables = []
        for i, c in enumerate((c1, c2)):
            theta = (i - 0.5) * bend

            def pts(x, y):
                x = np.array(x) - pivot
                y = side * np.array(y)
                return np.array(
                    [
                        x * np.cos(theta) - y * np.sin(theta),
                        x * np.sin(theta) + y * np.cos(theta),
                    ]
                )

            def fill(x, y, col):
                xy = pts(x, y)
                # Keep the joint waist in the bisector plane.
                at_joint = np.asarray(x) == pivot
                xy[0, at_joint] = 0.0
                ax.fill(*xy, color=col, lw=0)

            lo, hi = c.station - c.half, c.station + c.half
            a, d = guide(lo)
            b, e = guide(hi)
            fill([lo, lo, hi, hi], [c.cavity, c.radius, c.radius, c.cavity], navy)
            fill([lo, lo, hi, hi], [a - d, a + d, b + e, b - e], "white")
            cables.extend(pts([lo, hi], [a, b]).T)
            t = np.linspace(0, 1, 120)
            air = []
            for sign in (-1, 1):
                dry = c.surface(sign, True, t, 0)
                wet = c.surface(sign, False, t, 0)
                wall = np.vstack([dry, wet[::-1]])
                fill(wall[:, 2], wall[:, 0], teal)
                air.append(wet)
                x = wet[0, 2]
                end = pivot if sign == 1 - 2 * i else c.station + sign * 10
                fill([x, x, end, end], [0, c.hub, 2.15, 0], "#7297a8")
                fill([x, x, end, end], [0, 1.3, 1.3, 0], "#b8e6f7")
            air = np.vstack([air[0], air[1][::-1]])
            fill(air[:, 2], air[:, 0], "#b8e6f7")
            fill(
                [air[0, 2], air[-1, 2], air[-1, 2], air[0, 2]],
                [0, 0, c.hub, c.hub],
                "#b8e6f7",
            )
        ax.plot(*np.array(cables).T, color=amber, lw=3, solid_capstyle="round")
    ax.text(
        0,
        25,
        ["Straight", "30° between neighboring drums"][j],
        weight="bold",
        ha="center",
        size=14,
    )
fig.text(0.05, 0.091, "Orange    Tendons", color=amber, weight="bold")
fig.text(0.26, 0.091, "Teal    Diaphragms", color=teal, weight="bold")
fig.text(0.47, 0.091, "Light blue    Air passage", color="#427b9d", weight="bold")
fig.text(
    0.05,
    0.038,
    "Illustrative hinge motion only. The neck, tendon contacts and pressurized shapes require a coupled mechanical simulation.",
    size=11,
)
fig.savefig(OUT / "bend.png", dpi=155)
