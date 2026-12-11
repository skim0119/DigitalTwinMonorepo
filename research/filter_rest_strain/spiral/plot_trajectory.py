"""Plot the recorded spiral tip in the first measured base frame."""

import csv
import gzip

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

from protocol import CYCLE, PREFIX, REPEATS


def main():
    with gzip.open("recording.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    t = np.array([float(r["elapsed_s"]) for r in rows])
    tip = np.array([[float(r[f"arm_tip_{a}_m"]) for a in "xyz"] for r in rows])
    base = Rotation.from_quat([float(rows[0][f"arm_base_q{a}"]) for a in "xyzw"])
    xyz = 1000 * base.inv().apply(tip - tip[t <= PREFIX].mean(axis=0))
    colors = plt.cm.viridis(np.linspace(0.06, 0.87, REPEATS))
    fig, (path, height) = plt.subplots(
        1, 2, figsize=(10, 4.6), width_ratios=[1, 1.25], layout="constrained"
    )
    for i, color in enumerate(colors):
        local = t - PREFIX - CYCLE * i
        active = (local >= 0) & (local < CYCLE)
        x, y, z = xyz[active].T
        path.plot(x, y, color=color, lw=1.2, alpha=0.85, label=f"{i + 1}")
        height.plot(local[active], z, color=color, lw=1.2, alpha=0.85)
        if i == REPEATS - 1:
            for s in [5, 10, 15]:
                a, b = np.searchsorted(local[active], [s, s + 0.35])
                path.annotate(
                    "",
                    (x[b], y[b]),
                    (x[a], y[a]),
                    arrowprops=dict(arrowstyle="-|>", color=color, mutation_scale=13),
                )
    for idx, marker, name in [
        (np.searchsorted(t, PREFIX), "o", "Start"),
        (np.searchsorted(t, PREFIX + CYCLE * REPEATS) - 1, "X", "Finish"),
    ]:
        path.scatter(
            *xyz[idx, :2],
            marker=marker,
            s=53,
            color="#222222",
            edgecolor="white",
            zorder=8,
        )
        path.annotate(
            name,
            xyz[idx, :2],
            xytext=(-6, -13) if name == "Start" else (-19, 7),
            textcoords="offset points",
            fontsize=9,
        )
    path.set(
        aspect="equal",
        xlabel="Base x displacement (mm)",
        ylabel="Base y displacement (mm)",
        title="Top view",
    )
    height.set(
        xlabel="Time within cycle (s)",
        ylabel="Base z displacement (mm)",
        title="Vertical motion",
        xlim=(0, 24),
    )
    height.set_ylim(top=8.9)
    height.legend(
        *path.get_legend_handles_labels(),
        title="Cycle",
        ncol=6,
        fontsize=8,
        loc="upper center",
        handlelength=1,
        columnspacing=0.8,
    )
    for ax in (path, height):
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Measured tip trajectory over six spiral cycles", fontsize=15)
    fig.savefig("tip-trajectory.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
