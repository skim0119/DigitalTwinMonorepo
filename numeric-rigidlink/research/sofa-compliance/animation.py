"""Synchronized projection of simulated centerlines and collision envelopes."""

import ctypes as ct
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from layout import r

render = ct.CDLL("./build/render.so").render
render.argtypes = (
    [ct.c_void_p]
    + [ct.c_int] * 3
    + [ct.c_double] * 3
    + [ct.c_void_p] * 3
    + [ct.c_int, ct.c_void_p]
)
render.restype = None
ink = "#142f44"
rust = "#ba512e"
teal = "#00796f"
blue = "#32629a"
gray = "#627585"
plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "text.color": ink,
        "axes.edgecolor": gray,
    }
)
W, H = 1440, 900


def frames(i):
    d = np.load(f"build/rigid{i}.npz")
    a = d["phase"] + 0.72
    b = 0.30
    rot = np.array(
        [
            [np.cos(a), np.sin(a), 0],
            [-np.sin(a) * np.sin(b), np.cos(a) * np.sin(b), -np.cos(b)],
            [np.sin(a) * np.cos(b), -np.cos(a) * np.cos(b), -np.sin(b)],
        ]
    )
    free = np.load("build/free12_1_%d.npz" % (2 if i == 2 else 0))["x"]
    panels = [("Rigid links", rust, d["fastx"], d["balls"], d["free"], d["fast"])]
    for job, name, color in [
        ("fixed", "FEM  ·  same obstacle", blue),
        ("relative", "FEM  ·  shifted obstacle", teal),
    ]:
        if i == 1 and job == "relative":
            job = "fixed"
            name = "FEM  ·  passive control"
            mode = "passive"
        else:
            mode = "fast"
        v = np.load(f"build/all_{job}{i}_12_1_{mode}.npz")
        panels.append((name, color, v["x"], v["balls"], free, v["samples"]))
    fig = plt.figure(figsize=(12, 7.5), dpi=120)

    def text(x, y, msg, size=12, col=ink, bold=False, align="center"):
        return fig.text(
            x,
            y,
            msg,
            ha=align,
            va="center",
            fontsize=size,
            color=col,
            weight="bold" if bold else "normal",
        )

    text(0.04, 0.951, f"{i + 1:02}    /    {d['title']}", 21, ink, True, "left")
    text(0.96, 0.953, "SPIROB     /     CONTROLLER TRANSFER", 12, teal, True, "right")
    text(
        0.04,
        0.904,
        "Fast sensory + E–I unless labeled passive. Dashed traces show free motion. All arms use the same scale.",
        12,
        gray,
        False,
        "left",
    )
    data = []
    for j, (label, col, x, balls, ref, y) in enumerate(panels):
        cx = (j + 0.5) / 3
        text(cx, 0.845, label, 16, col, True)
        w, h = 438, 401
        left = int(W * cx - w / 2)
        scale = 1.31
        top = 163
        ax = fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H])
        ax.set(
            xlim=(-w / 2 / scale, w / 2 / scale), ylim=(-(h - 34) / scale, 34 / scale)
        )
        ax.axis("off")
        path = ref[:, -1] @ rot.T
        ax.plot(*path[:, :2].T, color=gray, lw=1.1, ls="--")
        (line,) = ax.plot([], [], color=col, lw=2.1)
        status = text(cx, 0.353, "", 14, col, True)
        obs = np.ascontiguousarray(np.c_[balls[:, :3] @ rot.T, balls[:, 3]])
        data.append(
            (
                left,
                obs,
                np.ascontiguousarray(x @ rot.T),
                np.array(to_rgb(col)) * 255,
                line,
                status,
            )
        )
    clock = text(0.95, 0.902, "", 12, ink, True, "right")
    charts = []
    for k, (bottom, label) in enumerate([(0.196, "Load (N)"), (0.057, "Payout (mm)")]):
        ax = fig.add_axes([0.102, bottom, 0.852, 0.105])
        ax.set(xlim=(0, 6), ylabel=label)
        for _, col, *_, y in panels:
            (line,) = ax.plot([], [], color=col, lw=1.7)
            charts.append((line, y[:, k]))
        vals = np.hstack([p[-1][:, k] for p in panels])
        span = max(0.01, np.ptp(vals))
        ax.set_ylim(vals.min() - 0.08 * span, vals.max() + 0.1 * span)
        ax.tick_params(top=True, right=True, labelbottom=k == 1)
        ax.grid(axis="x", color="#dee7eb", lw=0.65)
        if k == 1:
            ax.set_xlabel("Time since insertion (s)", labelpad=1)
        ax.locator_params(axis="y", nbins=3)
    fig.canvas.draw()
    bg = fig.canvas.copy_from_bbox(fig.bbox)
    ts = np.arange(2400) / 400
    for end in range(4, 601, 4):
        fig.canvas.restore_region(bg)
        clock.set_text(f"{end / 100:.2f} s")
        clock.draw(fig.canvas.get_renderer())
        for j, (_, _, xyz, _, line, status) in enumerate(data):
            line.set_data(*xyz[:end, -1, :2].T)
            peak = panels[j][-1][: end * 4, 0].max()
            status.set_text(f"Peak   {peak:.3f} N" if peak > 0 else "No contact")
            for obj in [status, line]:
                obj.draw(fig.canvas.get_renderer())
        for line, values in charts:
            line.set_data(ts[: end * 4], values[: end * 4])
            line.draw(fig.canvas.get_renderer())
        frame = np.asarray(fig.canvas.buffer_rgba())
        for left, obs, xyz, col, *_ in data:
            render(
                frame[top:, left:].ctypes.data,
                frame.strides[0],
                w,
                h,
                scale,
                w / 2,
                34,
                xyz[end - 1].ctypes.data,
                r.ctypes.data,
                obs.ctypes.data,
                len(obs),
                col.ctypes.data,
            )
        yield frame
    for _ in range(30):
        yield frame
    plt.close(fig)


if __name__ == "__main__":
    with subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            f"{W}x{H}",
            "-pix_fmt",
            "rgba",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "comparison.mp4",
        ],
        stdin=subprocess.PIPE,
    ) as p:
        for i in range(6):
            print("Rendering", i, flush=True)
            for frame in frames(i):
                p.stdin.write(frame)
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Video encoding failed")
