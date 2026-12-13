"""Plot the paired traces from quant.py --challenge --chip."""

from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 11,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
    }
)
root = Path(sys.argv[1])
fig, axes = plt.subplots(3, 3, figsize=(10, 6), sharex=True, layout="constrained")
t = np.arange(600) / 100
for j, case in enumerate(["middle_42", "distal_93", "middle_157"]):
    z = np.load(root / (case + ".npz"))
    a, b = z["reference"], z["data"]
    d = b - a
    changed = np.nonzero((z["spikes"] != z["reference_spikes"]).any(axis=1))[0]
    print(case, len(changed), changed[:1], np.sqrt(np.mean(d[:, 6] ** 2)))
    top, mid, bot = axes[:, j]
    top.set_title(case.replace("_", " · seed ").capitalize())
    top.plot(t, a[:, 6], color="#16476d", lw=1.9, label="Float")
    top.plot(t, b[:, 6], color="#db5729", ls="--", lw=1.25, label="Loihi 1")
    mid.plot(t, d[:, 6] * 1000, color="#973d26", lw=1.2)
    bot.plot(t, np.linalg.norm(d[:, 7:10], axis=1), color="#147464", lw=1.3)
    for ax in axes[:, j]:
        ax.set_xlim(0, 6)
        if len(changed):
            ax.axvline(t[changed[0]], color="0.45", ls=":", lw=1)
    bot.set_xlabel("Simulation time (s)")
    mid.set_ylim(-105, 105)
    bot.set_ylim(-0.1, 3.6)
axes[0, 0].legend(frameon=False, fontsize=9)
for ax, label in zip(
    axes[:, 0], ["Contact force (N)", "Loihi − float (mN)", "Tip separation (mm)"]
):
    ax.set_ylabel(label)
fig.savefig(root / "comparison.png", dpi=200)
