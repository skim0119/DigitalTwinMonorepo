"""Six paired sweeps with a causal, synchronized readout of the E–I circuit."""

import ctypes as ct
from pathlib import Path
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb

from primary import REFERENCE, obstacle
from figures import demo, sample, ink, teal, rust, violet, grey, pale
from study import radii
from experiments import episode

W, H, FPS = 1920, 1080, 50
native = ct.CDLL("./build/render.so")
render = native.render
render.argtypes = (
    [ct.c_void_p]
    + [ct.c_int] * 3
    + [ct.c_double] * 3
    + [ct.c_void_p] * 3
    + [ct.c_int, ct.c_void_p]
)
render.restype = None
BLUE = "#245aab"
GOLD = "#a05a00"
CASES = [
    (demo, "Yielding near the tip", "sphere", "original"),
    (dict(demo, s=0.60), "Longer contact near the base", "sphere", "passive"),
    (sample(182), "An obstacle inside the circle", "sphere", "original"),
    (dict(demo, s=0.78, R=15), "Five-lobed star", "star", "passive"),
    (dict(demo, s=0.78, R=15), "Curved crescent", "crescent", "passive"),
    (dict(demo, s=0.78, R=15), "Twisted S", "twist", "passive"),
]


def camera(phase):
    a, b = phase + 0.72, 0.30
    return np.array(
        [
            [np.cos(a), np.sin(a), 0],
            [-np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), -np.cos(b)],
            [np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), -np.sin(b)],
        ]
    )


def cell_display(fig, fast=False):
    """Individual spike lamps with 50 ms persistence, grouped as in the raster."""
    ax = fig.add_axes([0.224, 0.397, 0.134, 0.242])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    if not fast:
        ax.text(
            0.5, 0.965, "E–I reflex", fontsize=13, c=ink, weight="bold", ha="center"
        )
    ax.text(0.5, 0.06, "Spikes in the last 50 ms", fontsize=10, c=grey, ha="center")
    groups = []
    if fast:
        ax.text(
            0.5,
            0.975,
            "Sensory LIF",
            color=BLUE,
            fontsize=11,
            weight="bold",
            ha="center",
        )
        pos = ax.scatter(
            np.linspace(0.2, 0.8, 6),
            np.full(6, 0.918),
            s=52,
            edgecolor=BLUE,
            facecolor="white",
        )
        groups.append((pos, 32, 6, np.array(to_rgb(BLUE))))
    for side, x in enumerate([0.26, 0.74]):
        sign = ["+", "−"][side]
        for top, n, start, c, label in [
            (0.746, 12, side * 12, teal, "E"),
            (0.31, 4, 24 + side * 4, violet, "I"),
        ]:
            ax.text(
                x,
                top + (0.08 if n == 12 else -0.115),
                label + sign,
                color=c,
                fontsize=11,
                ha="center",
                weight="bold",
            )
            k = np.arange(n)
            pos = ax.scatter(
                x + (k % 4 - 1.5) * 0.084,
                top - (k // 4) * 0.074,
                s=49,
                edgecolor=c,
                linewidth=0.75,
                facecolor="white",
            )
            groups.append((pos, start, n, np.array(to_rgb(c))))
        d = 1 - 2 * side
        for a, b, color, end, arc in [
            ((x - 0.10 * d, 0.563), (x - 0.10 * d, 0.346), teal, "-|>", 0),
            ((x + 0.06 * d, 0.346), (1 - x - 0.06 * d, 0.518), violet, "-[", 0),
            ((x - 0.15 * d, 0.69), (x - 0.15 * d, 0.61), teal, "-|>", 2.2 * d),
        ]:
            ax.annotate(
                "",
                b,
                a,
                arrowprops=dict(
                    arrowstyle=end,
                    color=color,
                    lw=1.25,
                    mutation_scale=7 if color == violet else 10,
                    connectionstyle=f"arc3,rad={arc}",
                ),
            )
    return groups


def frames(fig, number, case, title, shape, comparison, fast=False):
    from sensory import PAIR, first as first_time

    sensors = np.zeros((600, 12))
    balls = obstacle(case, shape)
    trace = np.empty((600, 64))
    ring = np.empty((2400, 120), np.uint8)
    samples = np.empty((2400, 2))
    trials = []
    raw = []
    for row in episode(
        case,
        methods=list(PAIR) if fast else [comparison, "ei"],
        spiking=True,
        overrides=PAIR if fast else REFERENCE,
        sensory=sensors,
        events=ring,
        trace=trace,
        samples=samples,
        balls=None if shape == "sphere" else balls,
    ):
        trials.append(row)
        raw.append(samples.copy())
    rawold, rawnew = [r[:, 0] for r in raw]
    rough = 100 * (1 - abs(np.diff(rawnew, 2)).sum() / abs(np.diff(rawold, 2)).sum())
    (_, z, ref, c), (_, active, _, _) = trials
    left = "Passive" if comparison == "passive" else "Original E–I"
    spikes = trace[:, :32].astype(bool)
    if fast:
        left = "Smooth E–I"
        spikes = np.column_stack((spikes, sensors[:, :6].astype(bool)))
        aff = np.flatnonzero(spikes[:, 32:].any(1))[0]
        onset = first_time(rawold > 0, 2.5)
        delays = [first_time(abs(x[:, 1]) >= 0.1, 2.5) - onset for x in raw]
        # Envelope of pre-reset voltages, normalized by each cell's own threshold.
        ve = trace[:, 32:56] / np.tile(0.65 + 0.06 * np.arange(12), 2)
        vi = trace[:, 56:] / np.tile(0.35 + 0.15 * np.arange(4), 2)
        potentials = [
            (np.minimum(1, v.max(1)) + offset, col)
            for v, offset, col in [
                (sensors[:, 6:] / 0.16, 2.5, BLUE),
                (ve, 1.25, teal),
                (vi, 0, violet),
            ]
        ]
    np.testing.assert_allclose(
        active[:, 77],
        (spikes[:, :12].sum(1) - spikes[:, 12:24].sum(1)) / 12,
        atol=1e-12,
    )
    hit = np.flatnonzero((z[:, 73] > 0) | (active[:, 73] > 0))
    start, stop = hit[0], hit[-1]
    first, last = np.flatnonzero(spikes[:, :32].any(axis=1))[[0, -1]]
    peak = np.max(z[:, 73])
    relief = 100 * (1 - np.max(active[:, 73]) / peak)
    angle = camera(case["phase"])
    center = np.ascontiguousarray(
        np.column_stack((balls[:, :3] @ angle.T, balls[:, 3]))
    )
    fig.clear()
    dynamic = []

    def text(x, y, msg="", size=12, col=ink, bold=False, ha="left", live=False):
        tx = fig.text(
            x,
            y,
            msg,
            fontsize=size,
            color=col,
            ha=ha,
            va="center",
            weight="bold" if bold else "normal",
        )
        if live:
            dynamic.append(tx)
        return tx

    def rule(x, X, y, Y, col=pale, lw=0.85, live=False):
        ln = Line2D([x, X], [y, Y], color=col, lw=lw, transform=fig.transFigure)
        fig.add_artist(ln)
        if live:
            dynamic.append(ln)
        return ln

    text(
        0.033,
        0.954,
        f"SIMULATED ENCOUNTER     {number}  /  {len(CASES)}",
        11,
        teal,
        True,
    )
    text(0.033, 0.899, title, 24, ink, True)
    text(
        0.966,
        0.95,
        f"Station  {case['s']:.1%}      •      Obstacle scale  {case['R']:.1f} mm      •      Free circle radius  90 mm",
        13,
        ink,
        False,
        "right",
    )
    text(
        0.966,
        0.902,
        "Six sensory cells briefly amplify directional feedback. Both arms use the same CPG and motors."
        if fast
        else "Same spiking CPG on both sides. The smooth E–I reflex controls tendon payout on the right.",
        12,
        grey,
        False,
        "right",
    )
    rule(0.033, 0.966, 0.852, 0.852)
    rule(0.568, 0.568, 0.141, 0.823)
    from figures import full_events

    osc = fig.add_axes([0.231, 0.668, 0.13, 0.096])
    osc.set_title(
        "Fast   /   full cycle" if fast else "Smooth   /   full cycle",
        fontsize=11,
        loc="center",
    )
    osc.set(
        xlim=(-0.04, 6.04),
        ylim=(167 if fast else 159, -4),
        xticks=[0, 3, 6],
        xticklabels=["0", "3", "6 s"],
        yticks=[56, 140],
        yticklabels=["CPG", "E–I"],
    )
    osc.axhline(121.5, c=grey, lw=0.6)
    osc.tick_params(labelsize=9)
    waves = []
    trains = list(full_events(ring, trace))
    if fast:
        ticks, ids = np.nonzero(spikes[:, 32:])
        trains.append((ticks / 100, ids + 159, BLUE))
    for times, ids, col in trains:
        (line,) = osc.plot([], [], c=col, marker="|", ms=3.4, mew=1.2, ls="none")
        waves.append((line, times, ids))
        dynamic.append(line)
    pointer = osc.axvline(0, color=rust, lw=0.85)
    dynamic.append(pointer)
    lamps = cell_display(fig, fast)
    dynamic.extend(group[0] for group in lamps)
    arms = []
    for j, ((_, traj, _, _), label, col) in enumerate(
        zip(
            trials,
            [left, "Fast sensory + E–I" if fast else "Smooth E–I"],
            [rust, teal],
        )
    ):
        cx = 0.158 + j * 0.266
        text(cx, 0.808, label, 15, col, True, "center")
        # Use the exact same transform for the vector path and depth renderer.
        width, height = 464, 604
        scale = height / 289
        x, y = round(cx * W - width / 2), round(H * 0.241)
        ax = fig.add_axes([x / W, y / H, width / W, height / H])
        ax.set(xlim=(-width / (2 * scale), width / (2 * scale)), ylim=(-264, 25))
        ax.axis("off")
        path = ref[:, 66:69] @ angle.T
        ax.plot(*path[:, :2].T, c=grey, ls=(0, (4, 3)), lw=1.35)
        if j == 0:
            ax.plot([-93, -43], [-65, -65], c=grey, lw=1.1)
            ax.text(-68, -57, "50 mm", ha="center", color=grey, fontsize=10)
        (line,) = ax.plot([], [], c=col, lw=2.25)
        dynamic.append(line)
        peak_label = text(
            cx, 0.204, size=17, col=col, bold=True, ha="center", live=True
        )
        pigment = np.array(to_rgb(col)) * 255
        nodes = traj[:, 6:69].reshape(-1, 21, 3) @ angle.T
        warm = ref[:, 6:69].reshape(-1, 21, 3) @ angle.T
        arms.append(
            (
                traj,
                line,
                peak_label,
                pigment,
                nodes,
                warm,
                (x, H - y - height, width, height, scale),
            )
        )
    text(
        0.29,
        0.159,
        "Dashed circle shows free motion. The solid trace follows the simulated tip.",
        11,
        grey,
        False,
        "center",
    )
    lo, hi, spacing = (
        (1.2, 5.2, 0.5) if shape != "sphere" or start < 220 else (2.4, 3.6, 0.2)
    )
    sections = [
        (0.672, 0.122, "Normal load  (N)"),
        (0.506, 0.10, "Force rate  (N/s)"),
        (0.287, 0.153, "Smooth reflex   /   32 cells"),
        (0.144, 0.078, "Signed payout  (mm)"),
    ]
    if fast:
        sections[1] = (0.479, 0.135, "Membrane potential   /   threshold")
        sections[2] = (0.282, 0.138, "Spikes   /   38 cells")
        text(0.965, 0.637, "Peak per group, capped at 1", 10, grey, ha="right")
        text(0.965, 0.245, "0.10 mm response", 10, grey, ha="right")
        timing = text(0.29, 0.121, size=12, col=ink, bold=True, ha="center", live=True)
    plots = []
    cursors = []
    for j, (bottom, height, label) in enumerate(sections):
        ax = fig.add_axes([0.626, bottom, 0.34, height])
        ax.set(xlim=(lo, hi), xticks=np.arange(lo, hi + 0.001, spacing))
        ax.tick_params(labelsize=10, length=4, width=0.8, pad=4, labelbottom=(j == 3))
        for spine in ax.spines.values():
            spine.set_linewidth(0.8)
        ax.grid(axis="x", color="#e0e8eb", linewidth=0.65)
        text(0.626, bottom + height + 0.023, label, 12.5, ink, True)
        if j == 3:
            ax.set_xlabel(
                "Time since obstacle insertion (s)", fontsize=10.5, labelpad=1
            )
        if j == 2:
            ax.set(
                yticks=[5, 13, 21, 29],
                yticklabels=["E+", "I+", "E−", "I−"],
                ylim=(32, -1),
            )
            if fast:
                ax.set(
                    yticks=[-4, 5, 13, 21, 29],
                    yticklabels=["S", "E+", "I+", "E−", "I−"],
                    ylim=(32, -7),
                )
                ax.axhspan(-6.5, -0.5, color=BLUE, alpha=0.08, lw=0)
            for tick, col in zip(
                ax.get_yticklabels(), ([BLUE] if fast else []) + [teal, violet] * 2
            ):
                tick.set_color(col)
                tick.set_weight("bold")
            for edge in [11.5, 27.5]:
                ax.axhspan(edge, edge + 4, color=violet, alpha=0.10, linewidth=0)
            ax.axhline(15.5, color=pale, lw=1)
            activity = text(
                0.965,
                bottom + height + 0.023,
                size=12,
                col=violet,
                ha="right",
                live=True,
            )
            groups = [
                (0, 12, 0, teal),
                (24, 28, 12, violet),
                (12, 24, 16, teal),
                (28, 32, 28, violet),
            ]
            if fast:
                groups.append((32, 38, -6, BLUE))
            for k, K, offset, col in groups:
                ticks, rows = np.nonzero(spikes[:, k:K])
                (artist,) = ax.plot(
                    [], [], ls="none", marker="|", ms=5.0, mew=1.5, c=col
                )
                dynamic.append(artist)
                plots.append((artist, ticks, rows + offset))
        else:
            series = [
                [(rawold, rust), (rawnew, teal)],
                [
                    (400 * np.diff(rawold, prepend=0), rust),
                    (400 * np.diff(rawnew, prepend=0), teal),
                ],
                None,
                [(raw[0][:, 1], rust), (raw[1][:, 1], teal)],
            ][j]
            if fast and j == 1:
                series = potentials
            vals = np.array([arr for arr, col in series])
            span = np.ptp(vals)
            ax.set_ylim(vals.min() - 0.09 * span, vals.max() + 0.13 * span)
            ax.locator_params(axis="y", nbins=4)
            ax.axhline(0, c=pale, lw=0.9)
            if fast and j == 1:
                ax.set(
                    ylim=(-0.12, 3.62),
                    yticks=[3, 1.75, 0.5],
                    yticklabels=["S", "E", "I"],
                )
                for tick, (_, col), base in zip(
                    ax.get_yticklabels(), series, [2.5, 1.25, 0]
                ):
                    tick.set_color(col)
                    tick.set_weight("bold")
                    ax.axhline(base + 1, c=col, lw=0.75, ls="--", alpha=0.7)
                    ax.axhline(base, c=pale, lw=0.65)
            if fast and j == 3:
                for level in [-0.1, 0.1]:
                    ax.axhline(level, ls=":", lw=0.8, c=grey)
            for array, col in series:
                (artist,) = ax.plot([], [], c=col, lw=2 if j != 1 else 1.45)
                plots.append((artist, np.arange(len(array)), array))
                dynamic.append(artist)
        cursor = ax.axvline(lo, c=GOLD, lw=1, alpha=0.8)
        cursors.append(cursor)
        dynamic.append(cursor)
    info = text(0.965, 0.817, size=12, ha="right", live=True)
    clock = text(0.033, 0.044, size=13, bold=True, live=True)
    message = text(0.50, 0.044, size=13, col=teal, ha="center", bold=True, live=True)
    rate = text(0.966, 0.044, size=12, col=grey, ha="right", live=True)
    rule(0.033, 0.966, 0.080, 0.080, pale, 2)
    progress = rule(0.033, 0.033, 0.080, 0.080, teal, 2.5, True)
    for obj in dynamic:
        obj.set_animated(True)
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(fig.bbox)
    ticks = range(-50, 600)
    for i in ticks:
        fig.canvas.restore_region(background)
        end = max(0, i + 1)
        clock.set_text("Free sweep" if i < 0 else f"Simulation time   {i / 100:.2f} s")
        progress.set_xdata([0.033, 0.033 + 0.933 * end / 600])
        rate.set_text(
            "Half speed    /    10 ms per frame" if i < 599 else "End of cycle"
        )
        if i < 0:
            caption = "The arm follows its free circle."
        elif i < start:
            caption = "The obstacle is now in the path of the arm."
        elif i < first:
            caption = "Contact changes the tension in the six tendons."
        elif i <= last:
            caption = (
                "The smooth reflex spreads each payout change over several motor steps."
            )
        elif i < stop:
            caption = "Payout decays as the motor cycle continues."
        else:
            caption = (
                f"Force-rate variation fell by {rough:.1f}% in this encounter."
                if comparison == "original"
                else f"Peak normal load fell by {relief:.1f}% in this encounter."
            )
        if fast:
            if start <= i < aff:
                caption = "Contact begins. The six cells integrate tendon errors."
            elif aff <= i < first:
                caption = "Sensory spikes precede directional firing."
            elif first <= i <= last:
                caption = "The E–I pools choose which tendons to release."
            elif i >= max(stop, last + 1):
                caption = f"Peak load {'fell' if relief >= 0 else 'rose'} by {abs(relief):.1f}% with sensory feedback."

            def elapsed(ms):
                return f"{ms:g} ms" if end * 10 > ms + onset else "…"

            timing.set_text(
                f"From contact     •     Sensory spike  {elapsed(aff * 10 - onset)}     •     Payout   {elapsed(delays[0])}  vs  {elapsed(delays[1])}"
                if i >= start
                else ""
            )
        message.set_text(caption)
        pointer.set_xdata([end / 100] * 2)
        for line, times, ids in waves:
            n = np.searchsorted(times, end / 100)
            line.set_data(times[:n], ids[:n])
        for lampset, k, n, col in lamps:
            lit = spikes[max(0, end - 5) : end, k : k + n].any(axis=0)
            lampset.set_facecolors(np.where(lit[:, None], col, 1.0))
        activity.set_text(
            f"{spikes[:end, 32:].sum()} S    {spikes[:end, :24].sum()} E    {spikes[:end, 24:32].sum()} I"
            if fast
            else f"{spikes[:end, :24].sum()} excitatory     {spikes[:end, 24:].sum()} inhibitory"
        )
        info.set_text(
            f"{left}   {z[i, 73]:.2f}      {'Fast' if fast else 'Smooth'}   {active[i, 73]:.2f}"
            if i >= 0
            else ""
        )
        for traj, line, peak_label, pigment, nodes, warm, box in arms:
            line.set_data(*nodes[:end, -1, :2].T)
            peak_label.set_text("Peak   %.2f N" % np.max(traj[:end, 73], initial=0.0))
        for plot, idx, values in plots:
            step = 4 if len(values) == 2400 else 1
            size = np.searchsorted(idx, end * step)
            plot.set_data(idx[:size] / (100 * step), values[:size])
        for cursor in cursors:
            cursor.set_visible(lo <= i * 0.01 <= hi)
            cursor.set_xdata([i * 0.01, i * 0.01])
        for obj in dynamic:
            obj.draw(fig.canvas.get_renderer())
        frame = np.asarray(fig.canvas.buffer_rgba())
        for _, _, _, pigment, nodes, warm, (x, y, w, h, scale) in arms:
            pts = np.ascontiguousarray((warm if i < 0 else nodes)[i])
            render(
                frame[y:, x:].ctypes.data,
                frame.strides[0],
                w,
                h,
                scale,
                w / 2,
                25 * scale,
                pts.ctypes.data,
                radii.ctypes.data,
                center.ctypes.data,
                0 if i < 0 else len(center),
                pigment.ctypes.data,
            )
        yield i, frame
    for _ in range(65):
        yield 599, frame


def findings(fig):
    """Put the three illustrative cases in the context of the paired test."""
    from analysis import lower, read, select

    fig.clear()
    p = read("shapes")

    def text(x, y, label, size=15, c=ink, bold=False, align="left"):
        fig.text(
            x,
            y,
            label,
            ha=align,
            va="center",
            color=c,
            fontsize=size,
            weight="bold" if bold else "normal",
        )

    def rule(y):
        fig.add_artist(
            Line2D([0.056, 0.944], [y, y], lw=1, color=pale, transform=fig.transFigure)
        )

    text(
        0.056,
        0.918,
        "PAIRED SIMULATIONS     /     128 PLACEMENTS PER SHAPE",
        12,
        teal,
        True,
    )
    text(0.056, 0.832, "How often did the arm complete the sweep?", 26, ink, True)
    text(
        0.056,
        0.751,
        "Passage requires over 0.95 turns, radius above 10 mm and a final 0.5 s clear and within 5 mm of the free path.",
        15,
    )
    rule(0.668)
    headers = [
        "Obstacle",
        "Peak relief",
        "Impulse relief",
        "Passive passes",
        "E–I passes",
    ]
    xs = [0.056, 0.38, 0.575, 0.78, 0.944]
    for i, (x, title) in enumerate(zip(xs, headers)):
        text(x, 0.617, title, 14, grey, True, "right" if i else "left")
    rule(0.572)
    for j, (m, label, col) in enumerate(
        [
            ("sphere", "Sphere", ink),
            ("star", "Star", teal),
            ("crescent", "Crescent", ink),
            ("twist", "Twisted S", teal),
        ]
    ):
        a = select(p, "ei", m)
        b = select(p, "passive", m)
        vals = [
            label,
            f"{np.median(lower(a.peak, b.peak)):.1f}%",
            f"{np.median(lower(a.impulse, b.impulse)):.1f}%",
            str(b.passed.sum()),
            str(a.passed.sum()),
        ]
        for i, (x, val) in enumerate(zip(xs, vals)):
            text(x, 0.515 - j * 0.085, val, 16, col, i == 0, "right" if i else "left")
    rule(0.203)
    text(
        0.056,
        0.139,
        "Relief is the median paired reduction from passive drive. Load sums simultaneous normal forces across the lobes.",
        13,
    )
    text(
        0.056,
        0.088,
        "A lower contact load does not guarantee passage. Shape and placement both matter.",
        13,
        grey,
    )
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())


def movie(fast=False):
    fig = plt.figure(figsize=(16, 9), dpi=120)
    output = Path("build/sensory.mp4" if fast else "build/demo.mp4")
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pix_fmt",
            "rgba",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        count = 0
        for number, case in enumerate(CASES, 1):
            print(f"Scene {number} starts at {count / FPS:.2f} s", flush=True)
            for _, frame in frames(fig, number, *case, fast=fast):
                proc.stdin.write(frame)
                count += 1
        if fast:
            from sensory_report import findings as card

            final = card(fig)
        else:
            final = findings(fig)
        for _ in range(7 * FPS):
            proc.stdin.write(final)
            count += 1
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
    print(f"{count} frames at {FPS} frames/s")
    output.replace(output.name)
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--sensory", action="store_true")
    movie(parser.parse_args().sensory)
