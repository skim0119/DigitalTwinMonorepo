"""All arm drawings use simulated centerlines and the measured taper."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Circle, Polygon
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

from primary import REFERENCE, SHAPES, obstacle
from study import radii
from experiments import episode
from analysis import select, read, lower

ink = "#193147"
teal = "#00796f"
rust = "#c14924"
violet = "#7440a0"
grey = "#667888"
pale = "#d5dee1"
gold = "#ffbd60"
# Fail explicitly if the exact typeface is unavailable.
findfont("Times New Roman", fallback_to_default=False)
mpl.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.linewidth": 0.55,
        "axes.edgecolor": grey,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "font.family": "Times New Roman",
        "lines.linewidth": 1.4,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlesize": 8.5,
        "axes.titlelocation": "left",
    }
)
DIR = Path("figures")
demo = dict(id=0, s=0.9, R=14.0, f=0.0, phase=0.0)


def sample(idx):
    p = select(read("paired"))
    x = p[p.id == idx][0]
    return {k: x[k] for k in ["id", "s", "f", "phase", "R"]}


def data(case):
    rows = list(
        episode(
            case, methods=["passive", "ei", "guard"], overrides=REFERENCE, spiking=True
        )
    )
    return {m: z for m, z, _, _ in rows}, rows[0][2], rows[0][3]


def save(fig, name):
    DIR.mkdir(exist_ok=True)
    fig.savefig(DIR / (name + ".pdf"), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def title(ax, label):
    ax.set_title(label, pad=6)


def proj(x):
    # Orthographic projection. The base is on top.
    p = 0.79
    a = 0.35
    return (
        x
        @ np.array(
            [
                [np.cos(p), np.sin(p), 0],
                [-np.sin(p) * np.sin(a), np.cos(p) * np.sin(a), -np.cos(a)],
            ]
        ).T
    )


def arm(ax, nodes, color=teal):
    p = proj(nodes)
    for j in range(20):
        a, b = p[j : j + 2]
        v = b - a
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        i = radii[j] * n
        k = radii[j + 1] * n
        poly = [a + i, b + k, b - k, a - i]
        ax.add_patch(Polygon(poly, fc=color, edgecolor="white", lw=0.38))
        ax.add_patch(
            Polygon(
                [a + i, a + 0.48 * i, b + 0.48 * k, b + k],
                fc="white",
                ec="none",
                alpha=0.23,
            )
        )
    ax.add_patch(Circle(p[-1], radii[-1], fc=color, ec="white", lw=0.5))
    ax.fill_between([-24, 24], 0, 6, color=ink)


def ball(ax, c, R):
    ax.add_patch(Circle(c, R, fc=gold, ec="#a35206", lw=0.8))
    ax.add_patch(
        Circle(
            c + R * np.array([-0.27, 0.31]), R * 0.35, fc="white", ec="none", alpha=0.55
        )
    )


def context(ax, z, ref, ctr, R, t):
    ax.set_aspect("equal")
    ax.set_xlim(-106, 108)
    ax.set_ylim(-255, 20)
    ax.axis("off")
    p = proj(ref[:, 66:69])
    ax.plot(*p.T, color=grey, ls="--", lw=1)
    p2 = proj(z[:, 66:69])
    ax.plot(*p2[: t + 1].T, color=teal, lw=1.5)
    arm(ax, z[t, 6:69].reshape(-1, 3))
    ball(ax, proj(ctr), R)


def hero():
    zz, ref, c = data(demo)
    z = zz["ei"]
    fig = plt.figure(figsize=(3.35, 2.25))
    ax = fig.add_axes([0, 0, 0.5, 1])
    context(ax, z, ref, c, 14, 311)
    ax.annotate(
        "Base",
        xy=(-24, 5),
        xytext=(-94, -26),
        arrowprops=dict(arrowstyle="-", color=grey, lw=0.7),
    )
    ax.annotate(
        "Sphere",
        xy=proj(c) + [5, 11],
        xytext=(27, -117),
        arrowprops=dict(arrowstyle="-", color=grey, lw=0.7),
    )
    ax.plot([-94, -44], [-155, -155], lw=1, color=ink)
    ax.text(-69, -146, "50 mm", ha="center", fontsize=7)

    ax = fig.add_axes([0.55, 0.15, 0.44, 0.79])
    ax.set_aspect("equal")
    ax.add_patch(Circle(c[:2], 14, fc="#ffe3b8", ec="#a35206", lw=0.7))
    for traj, col, ls in [
        (ref, grey, "--"),
        (zz["passive"], rust, "-"),
        (z, teal, "-"),
    ]:
        ax.plot(*traj[:, 66:68].T, color=col, ls=ls, lw=1.25)
    ax.set(
        xlim=(28, 103),
        ylim=(-53, 53),
        xticks=[40, 60, 80, 100],
        yticks=[-40, 0, 40],
        xlabel="x (mm)",
    )
    ax.text(0.01, 1.03, "y (mm)", transform=ax.transAxes, fontsize=7)
    ax.annotate(
        "", xy=(40, 25), xytext=(40, -25), arrowprops=dict(arrowstyle="->", color=ink)
    )
    fig.legend(
        handles=[
            Line2D([], [], color=v, ls=ls, label=k)
            for v, ls, k in [
                (grey, "--", "Free"),
                (rust, "-", "Passive"),
                (teal, "-", "E–I reflex"),
            ]
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=3,
        handlelength=1.7,
        columnspacing=1.3,
    )
    save(fig, "encounter")


rhythm_colors = [ink, teal, rust, violet, "#3673bb", "#b4800d"]


def response():
    fig = plt.figure(figsize=(7, 3.35))
    rates = np.zeros((600, 8))
    next(episode(demo, methods=["ei"], rhythm=rates, overrides=REFERENCE, spiking=True))
    osc = fig.add_axes([0.025, 0.772, 0.216, 0.16])
    osc.set_title("A   Six CPG outputs", fontsize=8)
    for series, col in zip(rates[:, 2:].T, rhythm_colors):
        osc.plot(np.arange(600) * 0.01, series, color=col, lw=0.85)
    osc.set(
        xlim=(0, 6),
        ylim=(-1.2, 1.2),
        xticks=[0, 3, 6],
        xticklabels=["0", "3", "6 s"],
        yticks=[-1, 0, 1],
    )
    osc.tick_params(labelsize=6.5)
    left = fig.add_axes([0, 0.012, 0.255, 0.69])
    left.set(xlim=(0, 1), ylim=(0, 1))
    left.axis("off")

    def edge(x, y, X, Y, color=ink, end="-|>", arc=0):
        left.annotate(
            "",
            (X, Y),
            (x, y),
            arrowprops=dict(
                arrowstyle=end,
                color=color,
                lw=1.1,
                connectionstyle=f"arc3,rad={arc}",
                mutation_scale=8,
            ),
        )

    def label(x, y, s, c=ink):
        left.text(x, y, s, fontsize=7, ha="center", va="center", color=c)

    label(0.5, 0.965, "Six gauge residuals")
    edge(0.5, 0.94, 0.5, 0.87)
    label(0.5, 0.84, "CPG phase gate + deadband")
    for x, s in [(0.23, "+"), (0.77, "−")]:
        for y, lab, col in [
            (0.62, "E" + s + " ×12", teal),
            (0.37, "I" + s + " ×4", violet),
        ]:
            left.text(
                x,
                y,
                lab,
                color="white",
                ha="center",
                va="center",
                fontsize=7.3,
                bbox=dict(boxstyle="round,pad=.32", fc=col, ec="none"),
            )
        edge(x, 0.75, x, 0.655)
        edge(x, 0.59, x, 0.4, teal)
        edge(x, 0.405, 1 - x + (0.075 if s == "−" else -0.075), 0.577, violet, "-[")
        d = 1 if s == "+" else -1
        edge(x + d * 0.035, 0.65, x + d * 0.12, 0.65, teal, arc=-2 * d)
        outer = x - 0.195 * d
        left.plot([x - 0.107 * d, outer, outer], [0.62, 0.62, 0.286], c=teal, lw=0.9)
        left.annotate(
            "",
            (x - 0.026 * d, 0.286),
            (outer, 0.286),
            arrowprops=dict(
                arrowstyle="-|>", color=teal, lw=0.9, shrinkA=0, mutation_scale=8
            ),
        )

        label(x, 0.774, "positive" if s == "+" else "negative")
    label(0.5, 0.286, "E+ fraction − E− fraction")
    edge(0.5, 0.265, 0.5, 0.207)
    label(0.5, 0.178, "Two 50 ms filters → payout")
    for y, kind, col, sign in [
        (0.085, "excitation", teal, "-|>"),
        (0.025, "inhibition", violet, "-["),
    ]:
        edge(0.23, y, 0.39, y, col, sign)
        label(0.6, y, kind, col)
    gs = fig.add_gridspec(
        5,
        2,
        left=0.355,
        right=0.99,
        top=0.935,
        bottom=0.105,
        wspace=0.23,
        hspace=0.23,
        height_ratios=[1, 1.65, 1, 1, 1.25],
    )
    t = np.arange(600) / 100 - 3
    for j, case in enumerate([demo, sample(182)]):
        ax = [fig.add_subplot(gs[k, j]) for k in range(5)]
        zz, _, _ = data(case)
        tr = np.zeros((600, 64))
        _, z, _, _ = next(
            episode(case, methods=["ei"], trace=tr, overrides=REFERENCE, spiking=True)
        )
        ax[0].set_title(["B   Centered sphere", "C   Inner sphere"][j], fontsize=8)
        for k, a in enumerate(ax):
            a.set_xlim(-0.38, 0.54)
            a.axvline(0, color=pale, lw=0.7)
            a.tick_params(labelsize=6.5)
            a.set_xticks([-0.3, 0, 0.3])
            a.tick_params(labelbottom=k == 4)
            if not j:
                a.set_ylabel(
                    ["Input (N)", "Cells", "V / θ", "y (mm)", "Load (N)"][k],
                    fontsize=6.7,
                    labelpad=1,
                )
        ax[0].plot(t, z[:, 76], color=ink, lw=0.85)
        for start, end, base, col in [
            (0, 12, 0, teal),
            (24, 28, 12, violet),
            (12, 24, 16, teal),
            (28, 32, 28, violet),
        ]:
            ts, ids = np.nonzero(tr[:, start:end])
            ax[1].scatter(t[ts], base + ids, marker="|", s=8, lw=0.85, c=col)
        ax[1].set(
            ylim=(32, -1), yticks=[5, 13, 21, 30], yticklabels=["E+", "I+", "E−", "I−"]
        )
        ax[1].axhline(15.5, lw=0.4, color=grey)
        for lo in (11.5, 27.5):
            ax[1].axhspan(lo, lo + 4, color=violet, alpha=0.08, lw=0)
        ax[2].plot(t, tr[:, 32 + 12 * j] / 0.65, c=teal, lw=0.95)
        ax[2].plot(t, tr[:, 56 + 4 * j] / 0.35, c=violet, lw=0.8)
        ax[2].axhline(1, color=grey, ls=":", lw=0.6)
        for a, k in [(ax[3], 75), (ax[4], 73)]:
            if k == 73:
                a.plot(t, zz["passive"][:, k], color=rust, lw=1, label="Passive")
            a.plot(t, zz["guard"][:, k], color=ink, lw=0.95, ls="--", label="Single")
            a.plot(t, z[:, k], color=teal, lw=1.1, label="E–I")
        ax[4].set_xlabel("Time from mid-turn (s)", fontsize=7, labelpad=1)
        if j == 0:
            ax[4].legend(
                loc="upper left",
                fontsize=5.8,
                handlelength=1.25,
                labelspacing=0.1,
                borderaxespad=0.05,
            )
    save(fig, "response")


def maps():
    g = read("motor_grid")
    a = select(g, "ei")
    b = select(g, "passive")
    fig, axes = plt.subplots(
        1, 3, figsize=(6.9, 1.79), sharey=True, gridspec_kw=dict(wspace=0.15)
    )
    cm = LinearSegmentedColormap.from_list(
        "relief",
        [
            (0, "#ac3312"),
            (0.25, "#fff4e4"),
            (0.5, "#87d2bc"),
            (0.75, "#14867d"),
            (1, "#052e4c"),
        ],
    )
    cm.set_bad("#d4d8df")
    for j, (ax, f) in enumerate(zip(axes, [-0.45, 0, 0.45])):
        title(ax, ["A    Inner,  −0.45", "B    Centered,  0", "C    Outer,  +0.45"][j])
        matrix = np.full((21, 27), np.nan)
        mask = a.f == f
        matrix[
            (a.R[mask] - 5).astype(int), np.rint((a.s[mask] - 0.35) * 40).astype(int)
        ] = lower(a.peak[mask], b.peak[mask])
        im = ax.imshow(
            matrix,
            extent=(33.75, 101.25, 4.5, 25.5),
            origin="lower",
            aspect="auto",
            cmap=cm,
            vmin=-25,
            vmax=75,
            interpolation="nearest",
        )
        ax.set(
            xticks=[40, 60, 80, 100],
            yticks=[5, 10, 15, 20, 25],
            xlabel="Arm station (%)",
        )
        print(f, "range", np.nanmin(matrix), np.nanmax(matrix))
    axes[0].set_ylabel("Radius (mm)")
    cb = fig.colorbar(
        im,
        ax=axes,
        aspect=16,
        pad=0.025,
        fraction=0.037,
        ticks=[-25, 0, 25, 50, 75],
        extend="neither",
    )
    cb.ax.tick_params(left=True, right=True, direction="in")
    cb.set_label("Peak relief (%)")
    save(fig, "maps")


def outcomes():
    p = read("motor_test")
    a = select(p, "ei")
    b = select(p, "passive")
    h = lower(a.peak, b.peak)
    fig, axes = plt.subplots(1, 3, figsize=(7, 1.92), gridspec_kw=dict(wspace=0.43))
    ax = axes[0]
    title(ax, "A   E–I relief by placement")
    for mask, label, col in [
        (a.f < -0.25, "Inner", violet),
        (abs(a.f) <= 0.25, "Center", teal),
        (a.f > 0.25, "Outer", rust),
    ]:
        ax.scatter(a.s[mask] * 100, h[mask], s=3, c=col, alpha=0.32, lw=0)
        xx = np.arange(45, 100, 10)
        groups = [h[mask & (abs(a.s * 100 - x) < 5)] for x in xx]
        ax.plot(
            xx,
            [np.median(g) if len(g) >= 8 else np.nan for g in groups],
            color=col,
            marker="o",
            ms=3,
            label=label,
        )
    ax.set(
        xlabel="Arm station (%)",
        ylabel="Peak relief (%)",
        ylim=(-22, 82),
        xlim=(39, 101),
        xticks=[40, 60, 80, 100],
    )
    ax.legend(loc="upper left", fontsize=7, handlelength=1.4, labelspacing=0.14)
    ax = axes[1]
    title(ax, "B   Time to 0.10 mm")
    names = [
        ("rc", "RC", rust, "-"),
        ("ei", "E–I", teal, "-"),
        ("four", "Four", violet, "--"),
        ("guard", "Single", ink, ":"),
    ]
    for m, label, c, ls in names:
        z = select(p, m)
        valid = z.action >= 0
        t = np.sort(z.action[valid] - z.contact[valid])
        ax.step(
            t,
            np.arange(1, len(t) + 1) / len(z) * 100,
            where="post",
            c=c,
            ls=ls,
            lw=1.15,
            label=label,
        )
    ax.set(
        xlabel="Time after contact (ms)",
        ylabel="Responded (%)",
        xlim=(0, 1950),
        ylim=(-3, 104),
        xticks=[0, 600, 1200, 1800],
    )
    ax.legend(loc="lower right", fontsize=7, handlelength=1.7, labelspacing=0.11)
    ax = axes[2]
    title(ax, "C   Releases on clear turns")
    p = read("motor_noise")
    tags = ["nominal", "8", "12", "16", "noisy", "24", "28"]
    for (m, label, c, ls), mark in zip(
        [*names, ("filtered", "RC + θ", grey, "-.")], ["o", "s", "^", "D", "v"]
    ):
        rate = [100 * np.mean(select(p, m, "clear_" + tag).action >= 0) for tag in tags]
        ax.plot(
            np.arange(1, 8) * 0.04,
            rate,
            marker=mark,
            ms=3,
            lw=1.1,
            label=label,
            ls=ls,
            c=c,
        )
    ax.set(
        xlabel="Gauge noise SD (N)",
        ylabel="Clear turns triggered (%)",
        xlim=(0.031, 0.289),
        ylim=(-5, 105),
        xticks=[0.04, 0.12, 0.20, 0.28],
    )
    ax.legend(
        loc="upper left",
        fontsize=6.7,
        handlelength=1.55,
        labelspacing=0.12,
        borderpad=0.08,
    )
    save(fig, "outcomes")


def full_events(ring, trace):
    ticks, ids = np.nonzero(ring)
    yield ticks / 400, ids, ink
    for start, end, base, c in [
        (0, 12, 124, teal),
        (24, 28, 136, violet),
        (12, 24, 140, teal),
        (28, 32, 152, violet),
    ]:
        ticks, ids = np.nonzero(trace[:, start:end])
        yield ticks / 100, base + ids, c


def full_cycle():
    fig, axs = plt.subplots(
        2,
        1,
        figsize=(3.38, 1.97),
        sharex=True,
        gridspec_kw=dict(height_ratios=[2.6, 1], hspace=0.13),
    )
    ring = np.empty((2400, 120), np.uint8)
    tr = np.empty((600, 64))
    rates = np.empty((600, 8))
    _, z, _, _ = next(
        episode(
            dict(demo, s=0.6),
            methods=["ei"],
            spiking=True,
            events=ring,
            overrides=REFERENCE,
            trace=tr,
            rhythm=rates,
        )
    )
    ax = axs[0]
    for t, k, c in full_events(ring, tr):
        ax.scatter(t, k, marker="|", s=8, lw=0.8, color=c)
    ax.axhline(121.5, color=grey, lw=0.6)
    ax.set(
        xlim=(-0.03, 6.03),
        ylim=(158, -3),
        yticks=[0, 59, 119, 131, 147],
        yticklabels=["1", "60", "120", "+", "−"],
        ylabel="Cell",
    )
    ax.tick_params(labelsize=7)
    for col, series in zip(rhythm_colors, rates[:, 2:].T):
        axs[1].plot(np.arange(600) / 100, series, c=col, lw=0.85)
    axs[1].set(ylim=(-1.2, 1.2), ylabel="Drive", xlabel="Time after insertion (s)")
    for ax in axs:
        ax.fill_between(
            np.arange(600) / 100,
            0,
            1,
            where=z[:, 73] > 0,
            transform=ax.get_xaxis_transform(),
            color=gold,
            alpha=0.21,
            lw=0,
            zorder=-1,
        )
    save(fig, "cycle")


def shape_profiles():
    # The sphere panel enlarges the most active portion of the original trace.
    fig, axes = plt.subplots(1, 4, figsize=(7, 1.68), gridspec_kw=dict(wspace=0.37))
    for i, (ax, shape, name) in enumerate(
        zip(
            axes,
            ("sphere", *SHAPES),
            ("A   Tip sphere", "B   Star", "C   Crescent", "D   Twisted S"),
        )
    ):
        c = demo if not i else dict(demo, s=0.78, R=15)
        balls = obstacle(c, shape)
        samples = np.empty((2400, 2))
        title(ax, name)
        for (m, z, ref, center), color, style in zip(
            episode(
                c,
                methods=["passive", "original", "ei"],
                spiking=True,
                overrides=REFERENCE,
                balls=balls if i else None,
                samples=samples,
            ),
            [grey, rust, teal],
            ["--", "-", "-"],
        ):
            if not i and m == "passive":
                continue
            ax.plot(
                np.arange(2400) / 400,
                samples[:, 0].copy(),
                color=color,
                lw=0.95,
                ls=style,
            )
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        if i:
            ax.set(
                xlim=(1.4, 5.3),
                xticks=[2, 3, 4, 5],
                ylim=(-0.15, 3.35),
                yticks=[0, 1, 2, 3],
            )
            icon = ax.inset_axes([0.01, 0.59, 0.36, 0.39])
            icon.set_aspect("equal")
            icon.set(xlim=(-35, 35), ylim=(-35, 35))
            icon.axis("off")
            for x, y, z, r in balls:
                icon.add_patch(
                    Circle(
                        (
                            (x - center[0]) * np.cos(0.94)
                            + (y - center[1]) * np.sin(0.94),
                            center[2] - z,
                        ),
                        r,
                        fc=gold,
                        ec="#b66111",
                        lw=0.42,
                    )
                )
        else:
            ax.set(
                xlim=(2.9, 3.14),
                xticks=[2.9, 3, 3.1],
                ylim=(0.22, 0.58),
                ylabel="Normal load (N)",
                yticks=[0.3, 0.4, 0.5],
            )
    fig.legend(
        handles=[
            Line2D([], [], color=c, ls=ls, label=label)
            for label, c, ls in [
                ("Passive", grey, "--"),
                ("Original E–I", rust, "-"),
                ("Smooth E–I", teal, "-"),
            ]
        ],
        bbox_to_anchor=(0.5, 1.26),
        loc="upper center",
        ncol=3,
        fontsize=7.5,
    )
    save(fig, "shapes")


def failure():
    p = select(read("transfer"), "guard", "friction")
    fig, axs = plt.subplots(1, 2, figsize=(3.34, 1.8), gridspec_kw=dict(wspace=0.16))
    for ax, idx, tag in zip(
        axs, [20076, 20018], ["A    Radius loss", "B    Higher peak"]
    ):
        x = p[p.id == idx][0]
        case = {k: x[k] for k in ["id", "s", "f", "phase", "R"]}
        title(ax, tag)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        ax.set(xticks=[-80, 0, 80], yticks=[-80, 0, 80], xlabel="x (mm)")
        if ax is axs[0]:
            ax.set_ylabel("y (mm)")
        else:
            ax.tick_params(labelleft=False)
        ax.add_patch(Circle([0, 0], 10, fc=pale, ec=ink, lw=0.6))
        ax.set(xlim=(-114, 114), ylim=(-114, 114))
        for m, z, ref, c in episode(case, "friction", ["passive", "guard"]):
            if m == "passive":
                ax.plot(*ref[:, 66:68].T, color=grey, lw=0.75, ls="--")
                ax.add_patch(Circle(c[:2], x.R, fc=gold, ec="#a35206", lw=0.65))
            ax.plot(*z[:, 66:68].T, color=teal if m == "guard" else rust, lw=1.15)
            i = np.argmin(np.linalg.norm(z[:, 66:68], axis=1))
            ax.plot(
                *z[i, 66:68],
                "o",
                ms=3,
                mec="white",
                mew=0.4,
                color=teal if m == "guard" else rust,
            )
    save(fig, "failure")


if __name__ == "__main__":
    hero()
    response()
    maps()
    outcomes()
    shape_profiles()
    full_cycle()
