"""All arm drawings use simulated centerlines and the measured taper."""

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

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
mpl.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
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
        "font.family": "DejaVu Sans",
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
    rows = list(episode(case, methods=["passive", "lif", "guard"]))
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
    for j in range(19):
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
    z = zz["guard"]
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
                (teal, "-", "Gated LIF"),
            ]
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=3,
        handlelength=1.7,
        columnspacing=1.3,
    )
    save(fig, "encounter")


def response():
    fig, ax = plt.subplots(
        3,
        2,
        figsize=(6.86, 3.15),
        sharex="col",
        gridspec_kw=dict(height_ratios=[1, 1, 1.35], hspace=0.22, wspace=0.26),
    )
    t = np.arange(600) / 100 - 3
    for j, case in enumerate([demo, sample(182)]):
        zz, ref, c = data(case)
        title(
            ax[0, j],
            ["A    Centered sphere, 90% station", "B    Inner sphere, 91% station"][j],
        )
        for a in ax[:, j]:
            a.grid(axis="y", color=pale, lw=0.45)
            a.axvline(0, color=grey, lw=0.65, ls=":")
            a.set_xlim(-0.56, 0.75)
        for m, col, ls, lab in [
            ("passive", rust, "-", "Passive"),
            ("lif", violet, "--", "Lead LIF"),
            ("guard", teal, "-", "Gated LIF"),
        ]:
            z = zz[m]
            if m != "passive":
                ax[0, j].plot(t, z[:, 76], lw=0.95, color=col, ls=ls)
                ax[1, j].plot(t, z[:, 75], lw=1.3, color=col, ls=ls)
                q = np.flatnonzero(z[:, 77])
                ax[1, j].plot(
                    t[q],
                    z[q, 75],
                    ls="none",
                    marker="o",
                    ms=3.5,
                    mec="white",
                    mew=0.4,
                    color=col,
                )
            ax[2, j].plot(t, z[:, 73], color=col, label=lab, ls=ls)
        ax[2, j].set_xlabel("Time from nominal encounter (s)")
    for a, y in zip(ax[:, 0], ["Input (N)", "Payout (mm)", "Normal load (N)"]):
        a.set_ylabel(y)
    ax[2, 0].legend(loc="upper left", fontsize=7, handlelength=1.55, labelspacing=0.18)
    save(fig, "response")


def maps():
    g = read("grid")
    a = select(g, "guard")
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
    cb.set_label("Peak relief (%)")
    save(fig, "maps")


def outcomes():
    p = read("guard")
    b = select(p, "passive")
    a = select(p, "guard")
    h = lower(a.peak, b.peak)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 1.95), gridspec_kw=dict(wspace=0.37))
    ax = axes[0]
    title(ax, "A    Relief depends on placement")
    for j, (mask, label, col) in enumerate(
        [
            (a.f < -0.25, "Inner", violet),
            (abs(a.f) <= 0.25, "Center", teal),
            (a.f > 0.25, "Outer", rust),
        ]
    ):
        ax.scatter(a.s[mask] * 100, h[mask], s=4, c=col, alpha=0.38, lw=0)
        xx = np.arange(45, 100, 10)
        med = [
            np.median(h[mask & (abs(a.s * 100 - x) < 5)])
            if sum(mask & (abs(a.s * 100 - x) < 5)) >= 8
            else np.nan
            for x in xx
        ]
        ax.plot(xx, med, color=col, marker="o", ms=3, label=label)
    ax.set(
        xlabel="Arm station (%)",
        ylabel="Peak relief (%)",
        ylim=(-5, 82),
        xlim=(39, 101),
    )
    ax.legend(loc="upper left", fontsize=7, handlelength=1.7, labelspacing=0.12)
    ax = axes[1]
    title(ax, "B    Motion and load trade-off")
    for m, c, label, dx, dy in [
        ("guard", teal, "Gated", 4, -5),
        ("guardSmooth", teal, "Filtered gate", 3, -11),
        ("rate", violet, "Rate", -11, 6),
        ("prop4", grey, "P", 3, 4),
        ("soft", ink, "Soft spring", -34, -15),
        ("comparator", rust, "Threshold", 5, -2),
        ("radial", grey, "Radial", -18, 6),
    ]:
        z = select(p, m)
        x = np.median(lower(z.peak, b.peak))
        y = -np.median(lower(z.tv, b.tv))
        ax.plot(x, y, "o", color=c, ms=5, mec="white", mew=0.5)
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7,
            color=c,
        )
    ax.set(
        xlabel="Median peak relief (%)",
        ylabel="Velocity variation change (%)",
        xlim=(6, 26),
        ylim=(-18, 68),
    )
    ax.axhline(0, color=grey, lw=0.55, ls=":")
    save(fig, "outcomes")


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
        ax.axis("off")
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
    failure()
