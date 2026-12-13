"""Summarize both arms on the original clock. Do not count geometric misses as relief."""

import csv

import numpy as np
import matplotlib.pyplot as plt
from layout import gap

names = ["Distal", "Middle", "Inside", "Star", "Crescent", "Twisted S"]
methods = ["passive", "ei", "fast"]
rows = []


def first(condition):
    indices = np.flatnonzero(condition)
    return indices[0] * 2.5 if len(indices) else None


def group(i, job, n=12, sub=1):
    d = np.load(f"build/rigid{i}.npz")
    rigid = job == "rigid"
    free = (
        d["free"]
        if rigid
        else np.load(f"build/free{n}_{sub}_{2 if i == 2 else 0}.npz")["x"]
    )
    for m in methods:
        if rigid:
            x, y, balls, g = d[m + "x"], d[m], d["balls"], d[m + "g"]
        else:
            record = np.load(f"build/all_{job}{i}_{n}_{sub}_{m}.npz")
            x, y, balls, g = [record[k] for k in ("x", "samples", "balls", "g")]
            assert gap(free[-1], balls) > 0
        assert np.isfinite(y).all() and np.min(y[:, 0]) >= -1e-9
        f, p = y.T
        if m == "passive":
            onset = first(f > 1e-8)
            peak = f.max()
        act = first(abs(p) >= 0.1)
        if onset is None:
            assert act is None and f.max() < 1e-8
        tip = x[:, -1]
        error = np.linalg.norm(tip - free[:, -1], axis=1)
        angle = np.unwrap(np.arctan2(tip[:, 1], tip[:, 0]))
        turns = np.ptp(angle[[0, -1]]) / (2 * np.pi)
        passed = (
            turns > 0.95
            and np.min(np.linalg.norm(tip[:, :2], axis=1)) > 10
            and np.max(error[-50:]) < 5
            and f[-200:].max() < 1e-8
        )
        rows.append(
            dict(
                scene=names[i],
                placement=job,
                method=m,
                sectors=0 if rigid else n,
                substeps=sub,
                onset_ms=onset,
                delay_ms=act - onset if act is not None and onset is not None else None,
                peak_N=float(f.max()),
                relief_pct=100 * (1 - f.max() / peak) if peak > 1e-8 else None,
                impulse_Ns=f.sum() / 400,
                tip_rms_mm=np.mean(error**2) ** 0.5,
                peak_tension_N=g.max(),
                turns=turns,
                passage=int(passed) if onset is not None else None,
                free_radius_mm=np.median(np.linalg.norm(free[:, -1, :2], axis=1)),
            )
        )
    print(
        names[i],
        job,
        n,
        sub,
        [(round(v["peak_N"], 3), v["delay_ms"], v["passage"]) for v in rows[-3:]],
    )


for i in range(6):
    for job in ["rigid", "fixed", "relative"]:
        if i == 1 and job == "relative":
            continue
        group(i, job)
for n, s in [(18, 1), (12, 2)]:
    group(0, "relative", n, s)
assert len(rows) == 57
with open("results.csv", "w") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "font.size": 11,
        "pdf.fonttype": 42,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(10, 6.9), layout="constrained")
colors = ["#9aabbb", "#34699c", "#008075"]
for ax, job, title in zip(
    axes.flat,
    ["rigid", "fixed", "relative", "relative"],
    [
        "A   Rigid links, original obstacles",
        "B   FEM, original obstacles",
        "C   FEM, path-relative obstacles",
        "D   FEM, path-relative payout delay",
    ],
):
    delay = ax == axes[1, 1]
    for j, m in enumerate(methods):
        if delay and j == 0:
            continue
        selected = [v for v in rows[:51] if v["method"] == m and v["placement"] == job]
        xs = np.array([names.index(v["scene"]) for v in selected])
        y = [v["delay_ms"] if delay else v["peak_N"] for v in selected]
        ax.bar(
            xs + 0.235 * (j - (1.5 if delay else 1)),
            [np.nan if val is None else val for val in y],
            width=0.215,
            color=colors[j],
            label=["Passive", "Smooth E–I", "Sensory + E–I"][j],
        )
    ax.set_xticks(range(6), names)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=13)
    ax.set_ylabel("Delay to 0.10 mm (ms)" if delay else "Peak load (N)")
    ax.set_ylim(bottom=0, top=1.25 * ax.get_ylim()[1] if delay else 3.35)
    ax.grid(axis="y", color="#dae3ea", linewidth=0.6)
    ax.set_axisbelow(True)
    if job == "fixed":
        for j in [0, 2]:
            ax.text(j, 0.1, "Miss", ha="center")
    if job == "relative":
        ax.text(1, 0.04 * ax.get_ylim()[1], "Overlap", ha="center", color="#99421e")
    if job == "rigid":
        ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
fig.savefig("comparison.pdf")
fig.savefig("build/chart.png", dpi=110)
