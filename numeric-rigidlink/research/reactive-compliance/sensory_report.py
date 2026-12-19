"""Analysis and end card for the fast sensory LIF experiment."""

import numpy as np
from analysis import bootstrap, lower, read, select
from figures import ink, teal, rust, violet, grey, pale

BLUE = "#245aab"


def paired(name="sensory_new", tag="nominal"):
    data = read(name)
    fast, base = [select(data, m, tag) for m in ("fast", "ei")]
    np.testing.assert_array_equal(fast.id, base.id)
    np.testing.assert_array_equal(fast.contact, base.contact)
    return fast, base


def stats():
    a, b = paired()
    assert len(a) == 1024 and (a.contact >= 0).all()
    assert (a.sense >= a.contact).all()
    for cohort in (a, b):
        assert (cohort.action >= cohort.contact).all()
        assert (cohort.excite >= cohort.contact).all()
    for metric, delta in [
        ("E latency saved (ms)", b.excite - a.excite),
        ("Payout latency saved (ms)", b.action - a.action),
        ("Peak reduction (%)", lower(a.peak, b.peak)),
        ("Impulse reduction (%)", lower(a.impulse, b.impulse)),
        ("Added path RMS (mm)", a.rms - b.rms),
        ("Additional payout travel (%)", -lower(a.travel, b.travel)),
    ]:
        print(metric, bootstrap(delta))
    print(
        "Shape, paired responders, baseline/fast misses, paired delay saved (ms), peak reduction (%), peak rises >1%, baseline/fast passes"
    )
    for name in ["sphere", "star", "crescent", "twist"]:
        x, y = paired("sensory_shapes", name)
        valid = (x.action >= x.contact) & (y.action >= y.contact)
        print(
            name,
            valid.sum(),
            sum(y.action < 0),
            sum(x.action < 0),
            np.median((y.action - x.action)[valid]),
            np.median(lower(x.peak, y.peak)),
            sum(x.peak > y.peak * 1.01),
            y.passed.sum(),
            x.passed.sum(),
        )


def findings(fig):
    """Full-screen summary for the independent cohort."""
    a, b = paired()
    c = select(read("sensory_new"), "original")
    fig.clear()

    def text(x, y, label, size=15, col=ink, bold=False, align="left"):
        fig.text(
            x,
            y,
            label,
            fontsize=size,
            color=col,
            weight="bold" if bold else "normal",
            ha=align,
            va="center",
        )

    def rule(y):
        from matplotlib.lines import Line2D

        fig.add_artist(
            Line2D([0.055, 0.945], [y, y], lw=1, color=pale, transform=fig.transFigure)
        )

    text(
        0.055,
        0.922,
        f"INDEPENDENT TEST     /     {len(a):,} PAIRED SPHERE PLACEMENTS",
        13,
        teal,
        True,
    )
    text(0.055, 0.826, "How soon did the arm release cable?", 28, ink, True)
    text(
        0.055,
        0.744,
        "Times are measured from first contact. Each column shows the median across placements.",
        16,
    )
    xs = [0.055, 0.405, 0.562, 0.76, 0.94]

    def row(y, items, color, size=16):
        for i, (x, label) in enumerate(zip(xs, items)):
            text(x, y, label, size, color, i == 0, "right" if i else "left")

    rule(0.685)
    row(
        0.631,
        [
            "Controller",
            "First sensory spike",
            "First E spike",
            "0.10 mm payout",
            "Peak load",
        ],
        grey,
        14,
    )
    rule(0.58)
    for y, group, label, col in [
        (0.523, c, "Earlier E–I", ink),
        (0.435, b, "Smooth E–I", rust),
        (0.347, a, "Fast sensory + E–I", teal),
    ]:

        def latency(k):
            return f"{np.median(group[k] - group.contact):g} ms"

        row(
            y,
            [
                label,
                latency("sense") if group is a else "—",
                latency("excite"),
                latency("action"),
                f"{np.median(group.peak):.3f} N",
            ],
            col,
        )
    rule(0.28)
    text(
        0.055,
        0.212,
        f"Compared with smooth E–I, the median paired improvement was {np.median(b.action - a.action):g} ms in payout time and {np.median(lower(a.peak, b.peak)):.2f}% in peak load.",
        16,
        ink,
        True,
    )
    text(
        0.055,
        0.136,
        f"Peak load rose by more than 1% in {(a.peak > b.peak * 1.01).sum()} placements. Earlier payout did not always reduce peak force.",
        15,
    )
    text(
        0.055,
        0.068,
        "Closed-loop simulations    •    100 Hz gauge sampling    •    400 Hz mechanics    •    0.04 N gauge noise",
        12,
        grey,
    )
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    a, b = paired()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.1), layout="constrained")
    for ax, head in zip(
        axes.flat,
        [
            "A   Time from first contact",
            "B   Effect of contact location",
            "C   Peak force in matched trials",
            "D   Payout during clear sweeps",
        ],
    ):
        ax.set_title(head, loc="left", weight="bold", color=ink, fontsize=13, pad=9)
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.tick_params(direction="in", top=True, right=True, labelsize=10)
        ax.grid(axis="y", color=pale, lw=0.5, zorder=0)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    for x, label, c in [
        (a.sense, "Sensory spike", BLUE),
        (a.action, "Fast payout", teal),
        (b.action, "Smooth payout", rust),
    ]:
        ax.step(
            np.sort(x - a.contact),
            np.arange(1, len(a) + 1) / len(a),
            where="post",
            color=c,
            lw=1.7,
            label=label,
        )
    ax.set(
        xlabel="Delay (ms)",
        ylabel="Cumulative fraction",
        ylim=(0, 1.03),
        xlim=(0, max(b.action - b.contact) * 1.03),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right", fontsize=10, frameon=False)
    ax = axes[0, 1]
    centers = np.arange(45, 100, 10)
    values = [(b.action - a.action)[abs(a.s * 100 - x) < 5] for x in centers]
    lo, med, hi = np.array([np.percentile(y, [25, 50, 75]) for y in values]).T
    ax.errorbar(
        centers, med, yerr=[med - lo, hi - med], fmt="o-", capsize=4, color=teal
    )
    ax.set(
        xticks=centers,
        xlabel="Station along arm (% of length)",
        ylabel="Payout time saved (ms)",
        ylim=(0, hi.max() * 1.12),
    )
    ax.text(
        0.96,
        0.89,
        "Median and interquartile range",
        ha="right",
        transform=ax.transAxes,
        fontsize=10,
    )
    ax = axes[1, 0]
    x = a.s * 100
    change = lower(a.peak, b.peak)
    ax.scatter(x, change, c=np.where(change < -1, rust, teal), s=9, alpha=0.62, lw=0)
    ax.axhline(0, color=ink, lw=0.8, ls="--")
    ax.set(
        xlabel="Station along arm (% of length)",
        ylabel="Peak reduction vs. smooth E–I (%)",
        xlim=(39, 101),
    )
    ax.text(
        0.035,
        0.075,
        f"{sum(change < -1)} increases above 1%",
        color=rust,
        transform=ax.transAxes,
        fontsize=10,
    )
    ax = axes[1, 1]
    p = read("sensory_catch")
    for i, (method, label, col) in enumerate(
        [
            ("ei", "Smooth E–I", rust),
            ("single_input", "Single trigger", violet),
            ("fast", "Fast sensory + E–I", teal),
        ]
    ):
        counts = [
            sum(select(p, method, t).action >= 0)
            for t in ["clear4", "clear8", "clear20"]
        ]
        bars = ax.bar(
            np.arange(3) + (i - 1) * 0.24, counts, width=0.22, color=col, label=label
        )
        ax.bar_label(bars, fontsize=9, padding=2)
    ax.set(
        xticks=np.arange(3),
        xticklabels=["0.04", "0.08", "0.20"],
        ylim=(0, 305),
        yticks=[0, 64, 128, 192, 256],
        xlabel="Gauge noise SD (N)",
        ylabel="False payouts per 256 sweeps",
    )
    ax.legend(loc="upper left", fontsize=10, frameon=False)
    fig.savefig("figures/sensory.pdf")
    fig.savefig("figures/sensory.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    stats()
    plot()
