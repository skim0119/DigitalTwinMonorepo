"""Animate three numerical encounters, using solver states (no video input)."""

import subprocess
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from figures import (
    proj,
    radii,
    ink,
    teal,
    grey,
    rust,
    pale,
    ball,
    data,
    demo,
    sample,
)


def panel(fig, rect):
    a = fig.add_axes(rect)
    a.axis("off")
    a.set_aspect("equal")
    return a


def show(fig, case, title, i, pipe):
    zz, ref, center = data(case)
    fig.clear()
    fig.text(0.04, 0.93, f"{i}   /   {title}", fontsize=19, weight="bold", color=ink)
    fig.text(
        0.96,
        0.936,
        "NUMERICAL STUDY     /     HALF SPEED",
        fontsize=10,
        ha="right",
        color=grey,
    )
    fig.text(
        0.04,
        0.879,
        f"Station {case['s']:.0%}     •     Sphere radius {case['R']:.1f} mm     •     Circle radius 90 mm",
        fontsize=12,
    )
    fig.text(
        0.96,
        0.878,
        "Dashed line shows the free tip path",
        ha="right",
        fontsize=11,
        color=grey,
    )
    axes = []
    anim = []
    paths = []
    for j, (name, label, col) in enumerate(
        [
            ("passive", "Fixed motor program", rust),
            ("guard", "Gated tension reflex", teal),
        ]
    ):
        x = 0.025 + j * 0.266
        fig.text(
            x + 0.13, 0.805, label, ha="center", color=col, fontsize=14, weight="bold"
        )
        a = panel(fig, [x, 0.15, 0.258, 0.64])
        a.set(xlim=(-110, 110), ylim=(-264, 17))
        a.plot(*proj(ref[:, 66:69]).T, color=grey, ls="--", lw=1.3)
        a.fill_between([-26, 26], 0, 7, color=ink)
        (outline,) = a.plot([], [], color=col, lw=2.5)
        facets = []
        for k in range(19):
            patch = plt.Polygon(np.zeros((4, 2)), fc=col, ec="white", lw=0.8)
            a.add_patch(patch)
            facets.append(patch)
        tip = Circle((0, 0), radii[-1], fc=col, ec="white", lw=0.6)
        a.add_patch(tip)
        ball(a, proj(center), case["R"])
        balls = a.patches[-2:]
        text = fig.text(
            x + 0.13, 0.115, "", ha="center", color=col, fontsize=14, weight="bold"
        )
        axes.append((zz[name], outline, facets, tip, balls, text))
        anim.extend([outline, *facets, tip, *balls, text])
    ax = fig.add_axes([0.635, 0.48, 0.313, 0.30])
    ax.set(xlim=(0, 6), ylim=(0, 1.16 * max(zz["passive"][:, 73])), xlabel="Time (s)")
    ax.set_title("Contact force (N)", fontsize=13)
    ax.tick_params(labelsize=10)
    ax.grid(axis="y", lw=0.6, color=pale)
    for col in [rust, teal]:
        (line,) = ax.plot([], [], lw=2.4, c=col)
        paths.append(line)
        anim.append(line)
    ax2 = fig.add_axes([0.635, 0.17, 0.313, 0.16])
    ax2.set(
        xlim=(0, 6),
        ylim=(-2.1, max(3.0, max(zz["guard"][:, 75]) + 1)),
        xlabel="Time (s)",
    )
    ax2.set_title("Signed payout (mm)   /   Dots mark events", fontsize=11)
    ax2.axhline(0, color=pale, lw=1)
    ax2.tick_params(labelsize=10)
    (qline,) = ax2.plot([], [], lw=2, c=teal)
    (dots,) = ax2.plot([], [], "o", ms=6, mec="white", mew=0.8, color=ink)
    time = fig.text(0.04, 0.04, "", fontsize=11)
    fig.text(
        0.96,
        0.04,
        "One arm model   •   Same obstacle and command phase   •   Contact force is hidden from the reflex",
        fontsize=10,
        ha="right",
        color=grey,
    )
    anim.extend([time, qline, dots])
    for obj in anim:
        obj.set_animated(True)
    fig.canvas.draw()
    back = fig.canvas.copy_from_bbox(fig.bbox)
    for tick in [*range(-100, 600, 2), *([599] * 32)]:
        fig.canvas.restore_region(back)
        before = tick < 0
        time.set_text(
            "Free sweep" if before else f"{tick / 100:.2f} s after sphere insertion"
        )
        ts = np.arange(max(0, tick + 1)) * 0.01
        for j, (z, outline, facets, tip, balls, text) in enumerate(axes):
            nodes = proj((ref if before else z)[tick, 6:69].reshape(-1, 3))
            p = proj(z[: len(ts), 66:69])
            outline.set_data(*p.T)
            v = np.diff(nodes, axis=0)
            ns = (
                np.column_stack((-v[:, 1], v[:, 0]))
                / np.linalg.norm(v, axis=1)[:, None]
            )
            for k, patch in enumerate(facets):
                a, b = nodes[k : k + 2]
                u, w = ns[k] * radii[k], ns[k] * radii[k + 1]
                patch.set_xy([a + u, b + w, b - w, a - u])
            tip.center = nodes[-1]
            for art in balls:
                art.set_visible(not before)
            text.set_text("Peak   %.2f N" % np.max(z[: len(ts), 73], initial=0))
            paths[j].set_data(ts, z[: len(ts), 73])
        v = zz["guard"][: len(ts)]
        qline.set_data(ts, v[:, 75])
        events = v[:, 77] != 0
        dots.set_data(ts[events], v[events, 75])
        for obj in anim:
            obj.draw(fig.canvas.get_renderer())
        pipe.write(fig.canvas.buffer_rgba())


if __name__ == "__main__":
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    with subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            "1280x720",
            "-pix_fmt",
            "rgba",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "demo.mp4",
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for i, (case, title) in enumerate(
            [
                (demo, "Contact near the tip"),
                (dict(demo, s=0.60), "The same sphere closer to the base"),
                (sample(182), "An obstacle inside the sweep"),
            ]
        ):
            show(fig, case, title, i + 1, proc.stdin)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")
