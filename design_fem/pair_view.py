"""Evaluate opposing surfaces and render the solved pressure cycle."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import PolyCollection
from shapely.geometry import Polygon

root = Path(__file__).resolve().parents[1] / "data/design_fem/opposed"
d = np.load(root / "pair.npz")
X, w, fields, rows = d["X"], d["warp"], d["fields"], d["rows"]
p = rows[:, 0]
travel = 2 * rows[:, 1]
wet = int(d["wet"])
r, z = X.T
start = np.where((abs(r - 2.6) < 1e-6) & (z < 5))[0][-1]
stop = start + np.where(r[start:] > 11.35)[0][0] + 1
face = np.arange(start, stop)
inner = np.arange(np.where(r[:wet] > 11.17)[0][-1], wet)
band = inner[(r[inner] >= 5) & (r[inner] <= 9)]
assert len(face) > 40 and len(band) > 15


def xyz(u, idx, t):
    a = u[idx]
    R = (r[idx] + a[:, 0])[:, None]
    Z = (z[idx] + a[:, 1])[:, None] + w[idx, None] * np.cos(4 * t)
    T = 0
    for j in (0, 1):
        b = 4 * (j + 1) * t
        R = R + a[:, 2 + j * 3, None] * np.cos(b)
        Z = Z + a[:, 3 + j * 3, None] * np.cos(b)
        T = T + a[:, 4 + j * 3, None] * np.sin(b)
    return np.stack(
        [R * np.cos(t) - T * np.sin(t), R * np.sin(t) + T * np.cos(t), Z], axis=-1
    )


# Clearance bound from the two facing half-spaces, independent of relative phase.
theta = np.deg2rad(np.arange(0, 90, 0.5))
gap = []
profiles = []
for u in fields:
    q = xyz(u, slice(None), theta)
    gap.append(2 * q[inner, :, 2].min())
    profiles.append(q[band, :, 2])
    for v in q.transpose(1, 0, 2)[:91:5]:
        assert Polygon(np.c_[np.hypot(v[:, 0], v[:, 1]), v[:, 2]]).is_valid
assert min(gap) > 0
profiles = np.array(profiles)
angles = np.arange(0, 45.1, 0.5)
# Second objective: clearance at matching material stations of the corrugated band.
score = np.array(
    [(profiles + np.roll(profiles, i, axis=-1)).min() for i in range(len(angles))]
)
offset = angles[score.argmax()]
print(
    "angle, band gap aligned and best, whole gap",
    offset,
    score[0],
    max(score),
    min(gap),
)
print(
    "stroke, max branch difference, error percent, negative pivots",
    max(travel),
    abs(travel - travel[::-1]).max(),
    100 * max(abs(travel / max(travel) - p / 5)),
    max(rows[:, 2]),
)
np.savetxt(
    root / "phase.csv",
    np.c_[angles, score],
    delimiter=",",
    header="degrees,min_band_axial_spacing_mm",
    comments="",
)
np.savetxt(
    root / "cycle.csv",
    np.c_[p, travel, gap, rows[:, 2:4]],
    delimiter=",",
    header="psi,pair_travel_mm,clearance_bound_mm,negative_pivots,residual",
    comments="",
)
ink = "#18314b"
blue = "#2f65ae"
green = "#008873"
orange = "#cc6321"
plt.rcParams.update(
    {
        "font.size": 12,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig = plt.figure(figsize=(12, 5.6))
fig.text(
    0.065, 0.89, "Two opposed diaphragms in an 18.20 mm chamber", size=20, weight="bold"
)


def chart(ax):
    ax.plot(p[:21], travel[:21], color=green, lw=3, label="Loading")
    ax.plot(p[20:], travel[20:], "o", color=orange, mfc="white", label="Unloading")
    ax.set(
        xlabel="Gauge pressure (psi)",
        ylabel="Hub separation change (mm)",
        xlim=(-0.1, 5.1),
        ylim=(-0.2, 9.6),
    )
    ax.grid(color="#e0e9ee")
    ax.legend(frameon=False)


chart(fig.add_axes([0.075, 0.15, 0.39, 0.61]))
ax = fig.add_axes([0.58, 0.15, 0.38, 0.61])
ax.plot(angles, score, color=blue, lw=3, label="Corrugated band, radii 5–9 mm")
ax.axhline(min(gap), ls="--", color="#64768b", label="Whole face clearance bound")
ax.set(
    xlabel="Relative rotation (degrees)",
    ylabel="Minimum axial spacing (mm)",
    xlim=(0, 45),
    ylim=(0, max(score) + 1.5),
)
ax.legend(frameon=False)
ax.grid(color="#e0e9ee")
fig.savefig(root / "comparison.png", dpi=150)

fig = plt.figure(figsize=(12, 7.2))
fig.text(0.045, 0.918, "Opposed diaphragms   /   45° offset", size=21, weight="bold")
title = fig.text(0.956, 0.92, "", ha="right", size=17, weight="bold")
fig.text(0.045, 0.853, "3D membrane surfaces", weight="bold")
fig.text(0.045, 0.812, "End plates and common rim hidden")
view = fig.add_axes([0.005, 0.16, 0.535, 0.60])
view.set(xlim=(-12.5, 12.5), ylim=(-9, 12), aspect="equal")
view.axis("off")
meshes = []
for _ in range(2):
    mesh = PolyCollection([], edgecolors="face", linewidths=0.35)
    view.add_collection(mesh)
    meshes.append(mesh)
section = fig.add_axes([0.565, 0.525, 0.39, 0.33])
section.set(xlim=(-17, 17), ylim=(-10, 19), aspect="equal")
section.axis("off")
fig.text(0.76, 0.86, "Axial section", ha="center", weight="bold")
fig.text(0.76, 0.516, "Shared air cavity in light blue", ha="center", size=10)
ax = fig.add_axes([0.607, 0.103, 0.34, 0.328])
chart(ax)
(dot,) = ax.plot([], [], "o", ms=11, mec=ink)
label = fig.text(0.27, 0.115, "", weight="bold", size=17, ha="center")
fig.text(
    0.27, 0.058, "Quasi-static FEM   /   Interpolated playback", ha="center", size=11
)


def draw(t):
    k = min(int(t), len(p) - 2)
    f = t - k
    u = (1 - f) * fields[k] + f * fields[k + 1]
    h = (1 - f) * travel[k] + f * travel[k + 1]
    pressure = (1 - f) * p[k] + f * p[k + 1]
    title.set_text(("Loading" if t <= 20 else "Unloading") + f"    {pressure:.2f} psi")
    label.set_text(f"Extension   +{h:.2f} mm")
    dot.set_data([pressure], [h])
    dot.set_color(green if t <= 20 else orange)
    for artist in list(section.patches):
        artist.remove()
    ang = np.linspace(0, 2 * np.pi, 113)
    cuts = []
    for i, sign in enumerate((-1, 1)):
        phi = i * np.deg2rad(offset)
        a, b, c = xyz(u, face[::2], ang).transpose(2, 0, 1)
        x = a * np.cos(phi) - b * np.sin(phi)
        y = b * np.cos(phi) + a * np.sin(phi)
        z3 = sign * c + h / 2
        uv = np.stack([x, 0.205 * y + 0.979 * z3], axis=2)
        quads = np.stack(
            [uv[:-1, :-1], uv[1:, :-1], uv[1:, 1:], uv[:-1, 1:]], axis=2
        ).reshape(-1, 4, 2)
        xyz3 = np.stack([x, y, z3], axis=2)
        normal = np.cross(
            xyz3[1:, :-1] - xyz3[:-1, :-1], xyz3[:-1, 1:] - xyz3[:-1, :-1]
        )
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        light = np.clip(normal @ [-0.48, -0.65, 0.58], 0, 1)
        rgb = np.array([0.05, 0.17, 0.25]) + light[..., None] * (
            [0.32, 0.43, 0.65] if i == 0 else [0.1, 0.61, 0.39]
        )
        rgb[::8] *= 0.8
        rgb[:, ::14] *= 0.68
        order = np.argsort((0.205 * z3 - 0.979 * y)[:-1, :-1].ravel())
        meshes[i].set_verts(quads[order])
        meshes[i].set_facecolor(rgb.reshape(-1, 3)[order])
        v = xyz(u, slice(None), np.array([-phi]))[:, 0]
        cuts.append(np.c_[np.hypot(v[:, 0], v[:, 1]), sign * v[:, 2] + h / 2])
    for side in (-1, 1):
        air = np.vstack([cuts[0][:wet], cuts[1][:wet][::-1]])
        section.fill(side * air[:, 0], air[:, 1], color="#baebff")
        for v, col in zip(cuts, [blue, green]):
            section.fill(side * v[:, 0], v[:, 1], color=col)


draw(20)
fig.savefig(root / "peak.png", dpi=100)
writer = FFMpegWriter(
    fps=12, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "17"]
)
with writer.saving(fig, root / "pair.mp4", 100):
    for t in np.interp(
        np.arange(132), [0, 8, 59, 72, 123, 131], [0, 0, 20, 20, 40, 40]
    ):
        draw(t)
        writer.grab_frame()
