"""Plot both pressure branches and animate the actual Fourier boundary solution."""

import csv
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.animation import FFMpegWriter
import numpy as np

root = Path(__file__).resolve().parents[1] / "data/design_fem/solid"
choice = sys.argv[1] if len(sys.argv) > 1 else "K"
candidate = {"H": "H-4-.5", "K": "K-4-.55"}[choice]
names = ["R5 slope", "Four grooves", "Inward groove", "Outward arch", "Four lobes"]
colors = ["#516987", "#9675ac", "#cc652c", "#3971bc", "#007362"]
files = [
    "R5-3-0-.95-3-.25",
    "four-3-0-.95-3-.25",
    "one-3-0-.95-3-.125",
    "a14-3-0-.95-3-.25",
    candidate + "-.95-7-.25_h2",
]
data = [np.load(root / (f + ".npz")) for f in files]
ink = "#162d42"
plt.rcParams.update(
    {
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig = plt.figure(figsize=(13, 6.8))
fig.text(
    0.055, 0.914, "One chamber, one complete pressure cycle", fontsize=22, weight="bold"
)
fig.text(
    0.055,
    0.854,
    "Solid lines show loading from 0 to 5 psi. Open circles show unloading back to 0 psi.",
    size=14,
)
ax = fig.add_axes([0.072, 0.15, 0.49, 0.625])
ax.set(
    xlim=(-0.06, 5.08),
    ylim=(-0.08, 5.08),
    xlabel="Gauge pressure (psi)",
    ylabel="Mean axial extension (mm)",
)
ax.grid(color="#dae4ea")
fig.text(0.61, 0.755, "Diaphragm", weight="bold")
fig.text(0.855, 0.755, "At 5 psi", ha="right", weight="bold")
fig.text(0.958, 0.755, "Error", ha="right", weight="bold")
with (root / "cycle.csv").open("w") as stream:
    out = csv.writer(stream)
    out.writerow(
        [
            "design",
            "psi",
            "load_mm",
            "unload_mm",
            "difference_mm",
            "negative_load_pivots",
            "negative_unload_pivots",
        ]
    )
    for i, (name, col, d) in enumerate(zip(names, colors, data)):
        rows = d["rows"]
        j = len(rows) // 2
        a, b = rows[: j + 1], rows[j:][::-1]
        p, x = a[:, :2].T
        gap = x - b[:, 1]
        error = 100 * np.max(abs(x / x[-1] - p / 5))
        for k in range(len(p)):
            out.writerow([name, p[k], x[k], b[k, 1], gap[k], a[k, 2], b[k, 2]])
        print(name, x[-1], error, max(abs(gap)), max(rows[:, 2]), max(rows[:, 3]))
        ax.plot(p, x, color=col, lw=2.8 if i == 4 else 1.9)
        sel = np.arange(0, j + 1, j // 10)
        ax.plot(*b[sel, :2].T, "o", ms=5, mec=col, mfc="white", mew=1.3)
        y = 0.68 - 0.074 * i
        fig.text(0.61, y, name, color=col, weight="bold")
        fig.text(0.855, y, f"{x[-1]:.2f} mm", color=col, ha="right")
        fig.text(0.958, y, f"{error:.1f}%", color=col, ha="right")
fig.text(
    0.61,
    0.277,
    "Error is the largest departure from the line\nbetween the two endpoints, as a percentage\nof the extension at 5 psi.",
    linespacing=1.55,
)
fig.text(0.61, 0.12, "3D harmonic FEM   /   Quasi-static   /   Unloaded tip", size=11)
fig.savefig(root / "response.png", dpi=150)

d = data[-1]
X = d["X"]
r, z = X.T
# Isolate the exposed diaphragm from the continuous boundary, hub to rim.
start = np.where((abs(r - 2.6) < 1e-5) & (z < 12))[0][-1]
stop = start + np.where(r[start:] > 11.3)[0][0] + 1
idx = np.arange(start, stop)
assert len(idx) > 50 and np.all(np.diff(r[idx]) > 0)
theta = np.linspace(0, 2 * np.pi, 121)
C, S = np.cos(theta), np.sin(theta)


def surface(u):
    w = u[idx]
    R, T, Z = (
        (r[idx] + w[:, 0])[:, None],
        np.zeros_like(theta),
        (z[idx] + w[:, 1])[:, None] + d["warp"][idx, None] * np.cos(4 * theta),
    )
    for h in range(2):
        a = 4 * (h + 1) * theta
        R = R + w[:, 2 + 3 * h, None] * np.cos(a)
        T = T + w[:, 4 + 3 * h, None] * np.sin(a)
        Z = Z + w[:, 3 + 3 * h, None] * np.cos(a)
    return np.stack([R * C - T * S, R * S + T * C, Z], axis=-1)


fig = plt.figure(figsize=(12, 6.4))
fig.text(0.045, 0.91, "Four-lobed diaphragm", weight="bold", size=23)
fig.text(
    0.045,
    0.85,
    "Upper membrane surface   /   Cap and chamber walls hidden for visibility",
    size=13,
)
read = fig.text(0.95, 0.91, "", ha="right", size=18, weight="bold")
view = fig.add_axes([0.01, 0.13, 0.55, 0.65])
view.set(xlim=(-12, 12), ylim=(-8.5, 8.5), aspect="equal")
view.axis("off")
mesh = PolyCollection([], edgecolors="face", linewidths=0.32)
view.add_collection(mesh)
curve = fig.add_axes([0.625, 0.19, 0.33, 0.545])
curve.set(
    xlim=(-0.08, 5.1),
    ylim=(-0.1, 5),
    xlabel="Gauge pressure (psi)",
    ylabel="Extension (mm)",
)
curve.grid(color="#dce4eb")
rows = d["rows"]
j = len(rows) // 2
curve.plot([0, 5], [0, rows[j, 1]], "--", color="#98a4ae", label="Linear reference")
(loading,) = curve.plot([], [], color=colors[-1], lw=3, label="Loading")
(unloading,) = curve.plot(
    [], [], "o", color=colors[2], mfc="white", label="Unloading", ms=5
)
(dot,) = curve.plot([], [], "o", ms=10)
curve.legend(loc="upper left", frameon=False)
caption = fig.text(0.28, 0.092, "", ha="center", weight="bold", size=16)
fig.text(
    0.28,
    0.037,
    "Quasi-static equilibria, interpolated for playback",
    ha="center",
    size=10,
)
fields = d["fields"]


def render(t):
    k = min(int(t), len(rows) - 2)
    f = t - k
    p, x = ((1 - f) * rows[k] + f * rows[k + 1])[:2]
    xyz = surface((1 - f) * fields[k] + f * fields[k + 1])
    a, b, c = xyz.transpose(2, 0, 1)
    uv = np.stack([a, 0.55 * b + 0.835 * (c - 10.5)], axis=2)
    faces = np.stack(
        [uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]], axis=2
    ).reshape(-1, 4, 2)
    normal = np.cross(xyz[1:, :-1] - xyz[:-1, :-1], xyz[:-1, 1:] - xyz[:-1, :-1])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    shade = np.clip(normal @ [-0.56, -0.48, 0.67], 0, 1)
    rgb = np.array([0.02, 0.21, 0.26]) + shade[..., None] * [0.15, 0.54, 0.41]
    rgb[::10] *= 0.75
    rgb[:, ::10] *= 0.75
    order = np.argsort((0.55 * c - 0.835 * b)[:-1, :-1].ravel())
    mesh.set_verts(faces[order])
    mesh.set_facecolor(rgb.reshape(-1, 3)[order])
    loading.set_data(*rows[: min(int(t), j) + 1, :2].T)
    unloading.set_data(*rows[j : int(t) + 1, :2].T)
    dot.set_data([p], [x])
    dot.set_color(colors[-1] if t <= j else colors[2])
    read.set_text(("Loading" if t <= j else "Unloading") + f"    {p:.2f} psi")
    caption.set_text(f"Axial extension   {x:.2f} mm")


render(0)
fig.savefig(root / "shape.png", dpi=100)
if "movie" in sys.argv:
    writer = FFMpegWriter(
        fps=15, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "17"]
    )
    with writer.saving(fig, root / "cycle.mp4", 100):
        for t in np.interp(
            np.arange(180), [0, 10, 82, 97, 169, 179], [0, 0, j, j, 2 * j, 2 * j]
        ):
            render(t)
            writer.grab_frame()
