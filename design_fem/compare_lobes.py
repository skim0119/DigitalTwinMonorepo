"""Matched pressure paths, shape changes and sampled face separation."""

from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parents[1] / "data/design_fem/solid"
root = base / "lobes"
chosen = sys.argv[1] if len(sys.argv) > 1 else "ref0.035"
sources = [
    base / "K-4-.55-.95-7-.25_h2.npz",
    root / "opt0.1.npz",
    root / (chosen + ".npz"),
]
names = ["Four lobes", "Double wave A", "Double wave B"]
colors = ["#596e8a", "#c46520", "#007369"]
ink = "#153146"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
fig = plt.figure(figsize=(12, 7))
fig.text(
    0.06, 0.924, "How closely does travel follow pressure?", weight="bold", fontsize=21
)
fig.text(
    0.06,
    0.867,
    "Single chamber   /   3D solid FEM   /   Lines show loading and open circles show unloading",
)
ax = fig.add_axes([0.085, 0.475, 0.53, 0.305])
ax.set(
    xlabel="Pressure (psi)",
    ylabel="Deviation from linear (%)",
    xlim=(-0.06, 5.06),
    ylim=(-3, 3),
)
ax.grid(color="#e1e7ed")
ax.axhline(0, color="#8c9aa8")
fig.text(0.67, 0.77, "Geometry", weight="bold")
fig.text(0.875, 0.77, "At 5 psi", ha="right", weight="bold")
fig.text(0.96, 0.77, "Error", ha="right", weight="bold")
fig.text(
    0.67,
    0.44,
    "Error is the maximum absolute deviation\nfrom the line joining 0 and 5 psi, divided\nby travel at 5 psi.",
    linespacing=1.45,
)
table = []
for i, (src, name, color) in enumerate(zip(sources, names, colors)):
    d = np.load(src)
    p, x, neg, res, _ = d["rows"].T
    j = len(p) // 2
    assert np.allclose(p, p[::-1])
    delta = 100 * (x / x[j] - p / 5)
    gap = max(abs(x - x[::-1]))
    ax.plot(p[: j + 1], delta[: j + 1], color=color, lw=2)
    ax.plot(p[j:], delta[j:], "o", color=color, mfc="white", ms=4)
    y = 0.704 - 0.065 * i
    for pos, text, align in [
        (0.67, name, "left"),
        (0.875, f"{x[j]:.3f} mm", "right"),
        (0.96, f"{max(abs(delta)):.2f}%", "right"),
    ]:
        fig.text(pos, y, text, ha=align, color=color, weight="bold")
    table.append(x)
    r, z = d["X"].T
    start = np.where((abs(r - 2.6) < 1e-5) & (z < 12))[0][-1]
    upper = np.arange(start, start + np.where(r[start:] > 11.3)[0][0] + 1)
    end = np.where(r < 0.001)[0][0]
    lower = np.arange(r[:end].argmax() + 1, end)
    w = d["warp"]
    if w.ndim == 1:
        w = np.stack([w * 0, w, w * 0], axis=1)
    else:
        w = w[:, [1, 3, 6]]

    def surface(idx, t):
        return np.stack(
            [
                r[idx, None] * np.cos(t),
                r[idx, None] * np.sin(t),
                z[idx, None] + w[idx] @ np.cos(np.arange(3)[:, None] * 4 * t),
            ],
            axis=-1,
        )

    theta = np.linspace(0, np.pi / 4, 321)
    thickness = (
        cKDTree(surface(lower, theta).reshape(-1, 3))
        .query(surface(upper, theta).reshape(-1, 3))[0]
        .min()
    )
    print(name, x[j], max(abs(delta)), gap, max(neg), max(res), thickness)
    view = fig.add_axes([0.065 + i * 0.3, 0.065, 0.26, 0.235], projection="3d")
    X, Y, Z = surface(upper, np.linspace(0, 2 * np.pi, 193)).transpose(2, 0, 1)
    view.plot_surface(
        X,
        Y,
        Z,
        rcount=45,
        ccount=100,
        color=color,
        linewidth=0.13,
        edgecolor="#ffffff40",
    )
    view.set_box_aspect([22, 22, 5], zoom=1.45)
    view.set_zlim(6.5, 11.5)
    view.view_init(36, 25)
    view.set_axis_off()
    fig.text(0.2 + i * 0.3, 0.055, name, ha="center", color=color, weight="bold")
fig.text(0.06, 0.335, "Resting diaphragm surfaces", weight="bold", fontsize=13)
np.savetxt(
    root / "travel.csv",
    np.c_[p, np.array(table).T],
    delimiter=",",
    header="psi,four_mm,A_mm,B_mm",
    comments="",
)
fig.savefig(root / "comparison.png", dpi=150)
