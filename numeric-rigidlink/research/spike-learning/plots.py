import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from report import col

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 12,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "pdf.fonttype": 42,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), layout="constrained")
ax, b, c, d = axes.flat
red, blue, green, purple = "#ac4232", "#285890", "#00775f", "#8552a5"
x = np.arange(1, 9)
for m, name, color in [
    ("passive", "Passive", red),
    ("frozen", "Fixed reflex", blue),
    ("learn", "Learning LIF", green),
    ("analog", "Continuous learning", purple),
]:
    ax.plot(x, col(m).mean(0), "o-", color=color, label=name, ms=4, lw=2)
ax.set(xticks=x, ylim=(0, 0.58), xlabel="Lap", ylabel="Mean impulse (N·s)")
ax.legend(ncol=2, loc="upper center", frameon=False, fontsize=10)
y = col("learn")
p = col("passive")[:, 7]
z = col("learn", "z")[:, 0]
b.scatter(p, y[:, 7], c=z, cmap="viridis", s=19, alpha=0.9)
fig.colorbar(b.collections[0], ax=b, label="Depth from mount (mm)")
b.plot([0, p.max()], [0, p.max()], "--", color="grey")
b.set(
    xlabel="Passive impulse (N·s)",
    ylabel="Learned impulse (N·s)",
    xlim=(0, p.max() * 1.05),
    ylim=(0, p.max() * 1.05),
)
a = np.load("build/demo0.npz")["rows"]
time = np.arange(600) * 0.01
for j, k, name, color in [
    (0, 0, "Passive", red),
    (2, 0, "Learning, lap 1", blue),
    (2, 7, "Learning, lap 8", green),
]:
    c.plot(time, a[j, k, :, 1], color=color, label=name, lw=1.8)
c.set(
    xlim=(2.15, 4.5),
    ylim=(0, 0.95),
    xlabel="Time within lap (s)",
    ylabel="Normal force (N)",
)
c.legend(frameon=False, fontsize=10, loc="upper left")
for ix, name, color in [(8, "Reactive drive", blue), (7, "Learned drive", green)]:
    d.plot(time, a[2, 7, :, ix], label=name, color=color, lw=2)
d.axvline(
    time[np.flatnonzero(a[0, 0, :, 1] > 0)[0]],
    color=red,
    ls="--",
    label="Passive onset",
)
d.legend(frameon=False, fontsize=10, loc="upper right")
d.set(
    xlim=(2.15, 4.5), xlabel="Time within lap (s)", ylabel="Bend command reduction (mm)"
)
for panel, title in zip(
    axes.flat,
    [
        "A   Across 128 sphere placements",
        "B   Each placement on lap 8",
        "C   Example contact at site 1",
        "D   Anticipation at site 1 on lap 8",
    ],
):
    panel.set_title(title, loc="left", fontweight="bold")
fig.savefig("learning.png", dpi=170)
fig.savefig("learning.pdf")
