"""Validation figures with the fitted seed selected on training loss only."""

import argparse
import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from engine import Trial, groups, LAWS

ink = "#183044"
grey = "#50677b"
style = {
    "obs": ("Experiment", "#122f46", "-"),
    "frozen": ("Case 13", "#267f9e", "--"),
    "affine": ("Affine", "#c16b22", ":"),
    "neural": ("Neural", "#8c46a6", "-"),
}
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelcolor": grey,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "text.color": ink,
        "axes.titlecolor": ink,
        "pdf.fonttype": 42,
    }
)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def header(fig, title, note, legend=True):
    fig.text(0.06, 0.943, title, weight="bold", size=19, va="top")
    fig.text(0.06, 0.88, note, color=grey, size=10.5, va="top")
    if legend:
        fig.legend(
            handles=[
                Line2D([], [], ls=ls, lw=2.3, color=color, label=name)
                for name, color, ls in style.values()
            ],
            ncol=4,
            loc="upper right",
            bbox_to_anchor=(0.975, 0.956),
            handlelength=2.3,
            columnspacing=1.05,
            frameon=False,
        )


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#dfe6eb", lw=0.6)
    ax.tick_params(length=0)


def overview(out, folder, pdf):
    table = rows(out / "summary.csv")
    per = rows(out / "by_seed.csv")
    fig = plt.figure(figsize=(13, 7.7))
    header(
        fig,
        "SpiRob   /   Material law ablation",
        "Validation   •   3D tip position RMSE in mm   •   Lower is better   •   Protocols weighted equally within each regime",
        False,
    )
    layout = fig.add_gridspec(
        2, 2, left=0.118, right=0.951, bottom=0.147, top=0.754, wspace=0.37, hspace=0.81
    )
    for j, (regime, title) in enumerate(
        [
            ("large", "Large motion   /   Run 6"),
            ("small", "Small motion   /   Three protocols"),
        ]
    ):
        ax = fig.add_subplot(layout[0, j])
        current = [
            r
            for r in table
            if r["regime"] == regime and r["split"] == "validation" and r["law"] in LAWS
        ]
        limit = max(
            float(r["tip_mm"])
            for r in per
            if r["split"] == "validation" and r["regime"] == regime and r["law"] in LAWS
        )
        for i, law in enumerate(LAWS):
            record = next(r for r in current if r["law"] == law)
            mu = float(record["tip_mm"])
            vals = [
                float(r["tip_mm"])
                for r in per
                if r["split"] == "validation"
                and r["regime"] == regime
                and r["law"] == law
            ]
            name, col, _ = style[law]
            ax.barh(i, mu, height=0.58, color=col, alpha=0.89)
            if len(vals) > 1:
                ax.scatter(
                    vals,
                    np.linspace(i - 0.12, i + 0.12, len(vals)),
                    s=28,
                    color="white",
                    edgecolor=ink,
                    zorder=4,
                )
            ax.text(limit * 1.052, i, f"{mu:.2f}", va="center", size=12, weight="bold")
        ax.set_yticks([0, 1, 2], labels=[style[k][0] for k in LAWS])
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_xlim(0, limit * 1.24)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", weight="bold", size=13, pad=9)
    ax = fig.add_subplot(layout[1, 0])
    grid(ax)
    for k in ["affine", "neural"]:
        s = style[k]
        paths = sorted(folder.glob(k + "-*.jsonl"))
        losses = np.array(
            [[json.loads(v)["loss"] for v in f.read_text().splitlines()] for f in paths]
        )
        best = np.minimum.accumulate(losses, axis=1)
        ax.plot(best.mean(0), s[2], lw=2.5, color=s[1], label=s[0])
        ax.fill_between(
            np.arange(best.shape[1]), best.min(0), best.max(0), color=s[1], alpha=0.10
        )
    ax.legend(frameon=False, ncol=2, loc="lower left", fontsize=8)
    ax.set_title(
        "Training objective   /   Best so far",
        loc="left",
        weight="bold",
        size=13,
        pad=9,
    )
    ax.set_xlabel("Generation")
    ax.set_ylabel("Loss")
    ax = fig.add_subplot(layout[1, 1])
    ax.set_axis_off()
    ax.set_title(
        "Validation detail   /   Tip RMSE (mm)",
        loc="left",
        weight="bold",
        size=13,
        pad=9,
    )
    by = rows(out / "by_protocol.csv")
    for col, k in enumerate(LAWS):
        ax.text(
            0.55 + 0.19 * col,
            0.86,
            style[k][0],
            ha="right",
            color=style[k][1],
            weight="bold",
        )
    for i, (name, protocol, metric) in enumerate(
        [
            ("Deep bends ≥150 mm", "run6", "deep_mm"),
            ("Final 10 s of run 6", "run6", "tail_mm"),
            ("Transfers", "rates", "tip_mm"),
            ("Nested cycles", "cycles", "tip_mm"),
            ("Opposed pulls", "opposed", "tip_mm"),
        ]
    ):
        y = 0.677 - 0.17 * i
        ax.text(0, y, name)
        for col, k in enumerate(LAWS):
            v = next(
                r
                for r in by
                if r["split"] == "validation"
                and r["law"] == k
                and r["protocol"] == protocol
            )
            ax.text(
                0.55 + 0.19 * col,
                y,
                f"{float(v[metric]):.2f}",
                ha="right",
                color=style[k][1],
            )
    fig.text(
        0.06,
        0.034,
        "Bars show means. Each dot represents one fit. Shading spans the seed range. Only one historical large-motion validation protocol was available.",
        color=grey,
        size=9.5,
    )
    fig.savefig(out / "overview.png", dpi=160)
    pdf.savefig(fig)
    plt.close(fig)


def overlay(data, folder, out, pdf, name, protocol, selected):
    trial = Trial(data, name)
    t = trial.t
    y0 = trial.p0[1]
    obs = trial.tip - y0
    fig, axes = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True)
    fig.subplots_adjust(left=0.113, right=0.955, bottom=0.117, top=0.785, hspace=0.19)
    pretty = {
        "run6": "Historical validation",
        "rates": "Transfer speeds",
        "cycles": "Nested cycles",
        "opposed": "Opposed tendons",
    }
    header(
        fig,
        pretty[protocol],
        name
        + "     •     Tip displacement from preload in the model frame     •     Measured tensions",
    )
    for i, ax in enumerate(axes):
        grid(ax)
        ax.set_ylabel(["ΔX (mm)", "ΔY (mm)", "ΔZ (mm)", "3D error (mm)"][i])
        ax.set_xlim(0, t[-1])
    valid = trial.w > 0
    tx = t[valid]
    gap = np.flatnonzero(np.diff(tx) > 0.3) + 1
    for i in range(3):
        axes[i].plot(
            np.insert(tx, gap, np.nan),
            np.insert(obs[valid, i], gap, np.nan),
            lw=1.65,
            color=ink,
        )
    notes = []
    for law in LAWS:
        c = selected[law]
        err, trace = trial.rollout(law, c["weights"])
        pred = trace[:, 1, :3] - y0
        label, col, ls = style[law]
        for i in range(3):
            axes[i].plot(t, pred[:, i], ls, lw=1.45, color=col)
        e = np.linalg.norm(pred[valid] - obs[valid], axis=1)
        axes[-1].plot(
            np.insert(tx, gap, np.nan), np.insert(e, gap, np.nan), ls, lw=1.4, color=col
        )
        notes.append(
            label
            + ("" if law == "frozen" else f" (seed {c['seed']})")
            + f"   {err[2]:.2f} mm"
        )
    fig.text(0.06, 0.818, "     •     ".join(notes), weight="bold")
    axes[-1].set_ylim(bottom=0)
    axes[-1].set_xlabel("Elapsed time (s)")
    fig.text(
        0.06,
        0.028,
        "Examples use the lowest training loss for each law. The summary reports all fits. No trajectory alignment or pose resets after initialization.",
        size=9,
        color=grey,
    )
    pdf.savefig(fig, dpi=125)
    if name == "run6":
        fig.savefig(out / "run6.png", dpi=150)
    plt.close(fig)


def main(data, folder, out):
    selected = json.loads((out / "selected.json").read_text())
    with PdfPages(out / "overlays.pdf") as pdf:
        overview(out, folder, pdf)
        for name, (split, regime, protocol) in groups(data).items():
            if split == "validation":
                overlay(data, folder, out, pdf, name, protocol, selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "folder", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    main(a.data, a.folder, a.out)
