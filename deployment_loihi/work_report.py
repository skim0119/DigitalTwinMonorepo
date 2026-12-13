from collections import defaultdict
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
groups = defaultdict(list)
with (root / "work_trials.csv").open() as f:
    for row in csv.DictReader(f):
        groups[
            row["layout"], row["path"], row["controller"], float(row["seconds"])
        ].append(
            {
                k: float(v)
                for k, v in row.items()
                if k not in ["layout", "path", "controller"]
            }
        )
models = ["passive", "shared", "local", "six", "trained"]
times = sorted(set(k[-1] for k in groups))


def needed(rows, gate=40, rate=np.inf):
    peaks = [
        r["peak_N"]
        if r["gate_mm"] <= gate
        and r["rms_mm"] <= 20
        and r["end_mm"] <= 15
        and r["end_N"] < 1e-8
        and r["rate_mm_s"] <= rate
        else np.inf
        for r in rows
    ]
    return sorted(peaks)[int(np.ceil(0.9 * len(rows))) - 1]


def fastest(layout, path, model, limit, gate=40, rate=np.inf):
    return next(
        (
            t
            for t in times
            if needed(groups[layout, path, model, t], gate, rate) <= limit
        ),
        None,
    )


def med(rows, k):
    return np.median([r[k] for r in rows])


def summarize():
    fields = [
        "positive_mJ",
        "negative_abs_mJ",
        "net_mJ",
        "positive_mW",
        "travel_mm",
        "rate_mm_s",
        "peak_N",
        "rms_mm",
        "gate_mm",
        "end_mm",
    ]
    with (root / "work_summary.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "layout",
                "path",
                "controller",
                "seconds",
                "trials",
                *["median_" + k for k in fields],
                "passes_at_0.8N",
                "required_cap_N",
            ]
        )
        for (layout, path, m, t), rows in groups.items():
            minimum = needed(rows, 40, 50)
            writer.writerow(
                [
                    layout,
                    path,
                    m,
                    t,
                    len(rows),
                    *[med(rows, k) for k in fields],
                    sum(needed([r], 40, 50) <= 0.8 for r in rows),
                    minimum if np.isfinite(minimum) else "",
                ]
            )
    with (root / "work_limits.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "layout",
                "path",
                "controller",
                "gate_mm",
                "rate_mm_s",
                "force_limit_N",
                "fastest_s",
                "sweeps_min",
            ]
        )
        for layout in ["pair", "six"]:
            for path in ["eight", "loop"]:
                for m in models:
                    for gate, rate in [
                        (30, 50),
                        (35, 50),
                        (40, 50),
                        (45, 50),
                        (40, np.inf),
                    ]:
                        for cap in np.arange(5, 19) / 10:
                            t = fastest(layout, path, m, cap, gate, rate)
                            writer.writerow(
                                [
                                    layout,
                                    path,
                                    m,
                                    gate,
                                    rate,
                                    cap,
                                    t,
                                    60 / t if t else "",
                                ]
                            )


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    colors = ["#374857", "#00816c", "#2968b1", "#aa432c", "#815197"]
    styles = ["-", "-", "-", "--", ":"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.2))
    fig.subplots_adjust(
        top=0.84, left=0.09, right=0.98, hspace=0.44, wspace=0.23, bottom=0.12
    )
    for j, key in enumerate(["eight", "loop"]):
        top, bot = ax[:, j]
        top.set_title(
            ["Figure eight", "Asymmetric loop"][j], weight="bold", size=16, pad=10
        )
        for i, m in enumerate(models):
            g = [groups["six", key, m, t] for t in times]
            x = np.array([60 / t for t in times])
            y = np.array([med(r, "positive_mJ") for r in g])
            opts = dict(color=colors[i], ls=styles[i], lw=2.4 if m != "six" else 1.5)
            top.plot(x, y, **opts)
            minimum = np.array([needed(r, 40, 50) for r in g])
            caps = np.unique(np.r_[0.5, minimum[np.isfinite(minimum)], 1.8])
            rates = [max(x[minimum <= c], default=0) for c in caps]
            bot.step(caps, rates, where="post", **opts)
        top.axvline(10, color="#8696a0", lw=1, ls="--")
        top.set(
            xlabel="Commanded sweeps per minute",
            ylabel="Positive work (mJ per sweep)",
            xlim=(4, 61),
            ylim=(300, 850),
        )
        bot.axvline(0.8, color="#8696a0", lw=1, ls="--")
        bot.set(
            xlabel="Allowed peak summed load (N)",
            ylabel="Fastest qualifying sweeps/min",
            xlim=(0.5, 1.8),
            ylim=(-1, 29),
        )
        for a in (top, bot):
            a.set_axisbelow(True)
            a.grid(axis="y", alpha=0.23)
    fig.legend(
        ax[0, 0].lines[:5],
        ["Passive", "Shared E–I", "Local E–I", "Six sensory", "Trained local"],
        loc="upper center",
        ncol=5,
        frameon=False,
    )
    fig.text(
        0.53,
        0.024,
        "Six spheres   •   Top includes all runs. Bottom requires task completion and a tendon rate ≤ 50 mm/s. Zero means no qualifying speed.",
        ha="center",
        size=11,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(root / ("work_speed." + ext), dpi=175)
    fig.savefig(root / "build/work_preview.png", dpi=90)


if __name__ == "__main__":
    summarize()
    plot()
