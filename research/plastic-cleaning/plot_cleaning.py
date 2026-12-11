"""Render the nominal released shapes from run.py's results.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

here = Path(__file__).resolve().parent
report = json.loads((here / "results.json").read_text())
guide = np.array(report["guide_mm"])
pad = np.array(report["pad_xy_mm"])
scene = report["scene"]
fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
x, y = np.meshgrid(np.linspace(-30, 280, 620), np.linspace(-30, 180, 420))
distance = np.full(x.shape, np.inf)
for start, step in zip(guide[:-1], np.diff(guide, axis=0)):
    dx, dy = x - start[0], y - start[1]
    t = np.clip((dx * step[0] + dy * step[1]) / (step @ step), 0, 1)
    distance = np.minimum(distance, np.hypot(dx - t * step[0], dy - t * step[1]))
width = scene["channel_half_width_mm"]
ax.contourf(x, y, distance, levels=[-1, width], colors=["#e4eff1"])
ax.contour(x, y, distance, levels=[width], colors=["#788d91"], linewidths=1)
for key, label, color, style in [
    ("plastic", "Plastic", "#006b70", "-"),
    ("linear_elastic", "Linear elastic", "#a64e10", "--"),
]:
    nodes = np.array(report["materials"][key]["released_nodes_mm"])
    ax.plot(*nodes.T, style, color=color, label=label, linewidth=2)
    ax.add_patch(Circle(nodes[-1], scene["brush_radius_mm"], fill=False, color=color))
ax.plot(*pad, marker="*", color="#82134c", markersize=10)
ax.annotate("Cleaning strip\n(end view)", pad, (112, 159),
            arrowprops=dict(arrowstyle="->"), fontsize=10)
ax.annotate("Elastic brush", (262.43, 8), (222, 42),
            arrowprops=dict(arrowstyle="->"), fontsize=10)
ax.set(aspect="equal", xlabel="Transverse x (mm)", ylabel="Transverse y (mm)")
ax.legend(loc="upper left", frameon=False)
fig.savefig(here / "Manuscript/released-shapes.pdf")
