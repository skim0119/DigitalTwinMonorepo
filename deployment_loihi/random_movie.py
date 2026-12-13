"""Five synchronized arm views, matched sensory rasters and phase-scaled CPG replay."""

import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageColor
from present import font, ink, muted, render

labels = ["Passive", "Shared E–I", "Local E–I", "Six sensory", "Trained local"]
colors = ["#905039", "#155ca8", "#047c69", "#8b469d", "#b7550d"]
paint = np.array([ImageColor.getrgb(c) for c in colors], float) * 1.16
W, H = 1920, 1080
red = "#bb3027"
pale = "#eaf0f4"


def text(d, x, y, s, size=24, col=ink, bold=False, anchor="lm"):
    d.text((x, y), s, font=font(size, bold), fill=col, anchor=anchor)


def backdrop(nodes, rad, balls):
    mask = Image.new("L", (320, 310))
    shadow = ImageDraw.Draw(mask)

    def cast(p):
        return 160 + p[0] + 0.18 * (115 + p[2]), 26 - p[1] + 0.15 * (115 + p[2])

    for j, p in enumerate(nodes):
        x, y = cast(p)
        r = rad[j]
        if j:
            shadow.line([cast(nodes[j - 1]), (x, y)], 44, round(2 * r))
        shadow.ellipse((x - r, y - r, x + r, y + r), 44)
    for p in balls:
        x, y = cast(p)
        r = p[3]
        shadow.ellipse((x - r, y - r, x + r, y + r), 70)
    im = Image.new("RGBA", mask.size, "white")
    im.paste(ink, (0, 0, *mask.size), mask.filter(ImageFilter.GaussianBlur(6)))
    return np.array(im)


def scene(idx, key, path):
    src = np.load(f"build/clip{idx}.npz")
    pose, balls, f, work, spikes, target = [
        src[k] for k in ["pose", "balls", "force", "work", "spikes", "target"]
    ]
    active = src["loads"] > 1e-8
    u, v = np.cos(np.radians(24)), np.sin(np.radians(24))
    c, s = np.cos(np.radians(-28)), np.sin(np.radians(-28))
    cam = np.array([[1, 0, 0], [0, -v, -u], [0, u, -v]]) @ np.array(
        [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    )
    xyz = np.ascontiguousarray(pose[:, :, :, :3] @ cam.T)
    rad = np.ascontiguousarray(pose[0, 0, :, 3])
    ballcam = np.ascontiguousarray(np.c_[balls[:, :3] @ cam.T, balls[:, 3]])
    n = len(target)
    ymax = max(1.2, np.ceil(f.max() * 2) / 2)
    cohort = "random" if idx < 36 else "grazing"
    row = idx if idx < 36 else idx - 36
    summary = np.load(f"build/plot_{cohort}.npz")
    passed = summary["qualified"][row, key, list(summary["periods"]).index(n / 100)]
    successes = summary["passes"][row, key, list(summary["periods"]).index(n / 100)]
    best = summary["speed"][row, key]
    base = Image.new("RGB", (W, H), pale)
    d = ImageDraw.Draw(base)
    d.rectangle((0, 0, W, 100), ink)
    text(
        d,
        34,
        33,
        f"{path}    /    Layout {idx:02}    /    {len(balls)} spheres",
        36,
        "white",
        True,
    )
    text(
        d,
        35,
        74,
        f"Simulated arm     •     {n / 100:g} s per sweep     •     0.8 N peak limit     •     50 mm/s tendon limit",
        23,
        "#c7e2ec",
    )
    text(d, 1070, 30, "Movement spikes", 22, "white", True)
    text(d, 1070, 64, "120 cells by phase", 20, "#c7e2ec")
    for i in range(2):
        for time, cell in zip(*np.nonzero(src["events"])):
            x = 1260 + 220 * (i + time / 2400)
            y = 80 - 62 * cell / 120
            d.line((x, y - 2, x, y + 2), "#8ae3da", 2)
    d.line((1480, 13, 1480, 87), "#6b8597", 1)
    text(
        d,
        28,
        1052,
        "Plan view     +X right  /  +Y down     •     Dashed target     •     Red sphere in contact",
        22,
        muted,
    )
    text(
        d,
        1892,
        1052,
        "Work spans two sweeps.   Pass threshold    15 of 16 noise trials   •   Passive    1 of 1",
        22,
        muted,
        False,
        "rm",
    )
    traces = []
    events = []
    for j, (name, color) in enumerate(zip(labels, colors)):
        x = 20 + 378 * j
        mid = x + 184
        d.rounded_rectangle((x, 112, x + 368, 1020), 14, "white")
        d.rounded_rectangle((x + 14, 122, x + 354, 128), 3, color)
        text(d, mid, 154, name, 31, color, True, "mm")
        text(d, x + 20, 500, "Top view", 21, muted, True)
        cy = 579
        d.line((mid - 117, cy, mid + 117, cy), "#91a6b4", 1)
        d.line((mid, cy - 108, mid, cy + 108), "#91a6b4", 1)
        text(d, mid + 121, cy, "+X", 19)
        text(d, mid + 6, cy + 101, "+Y", 19)
        text(d, mid - 16, cy - 12, "O", 16)
        for m in range(0, n, max(2, n // 42)):
            d.line(
                list(map(tuple, target[m : m + n // 85 + 1, :2] * 1.08 + [mid, cy])),
                muted,
                2,
            )
        left = x + 24
        right = x + 344
        for top, bot in [(740, 820), (863, 911)]:
            d.rectangle((left, top, right, bot), outline=muted, width=1)
            d.line((mid, top, mid, bot), "#a3b4c0", 1)
            for tx in np.linspace(left, right, 9):
                d.line((tx, bot, tx, bot - 4), muted, 1)
                d.line((tx, top, tx, top + 4), muted, 1)
        yy = 820 - 80 * 0.8 / ymax
        for xx in range(left, right, 10):
            d.line((xx, yy, xx + 5, yy), red, 2)
        text(d, left, 719, "Force", 23, ink, True)
        text(d, left, 843, "Sensory spikes" if j else "Feedback off", 21, muted)
        text(d, right, 843, f"0 – {2 * n / 100:g} s", 19, muted, False, "rm")
        traces.append(
            list(
                zip(
                    left + 320 * np.arange(1, 2 * n + 1) / (2 * n),
                    820 - f[j] * 80 / ymax,
                )
            )
        )
        events.append(list(zip(*np.nonzero(spikes[j]))))
        text(d, left, 943, "Positive work", 23, ink, True)

    def frame(k, hold=False):
        im = base.copy()
        d = ImageDraw.Draw(im)
        tx = 1260 + 440 * (k + 1) / (2 * n)
        d.line((tx, 12, tx, 87), "white", 2)
        text(
            d,
            1890,
            32,
            "Trial result" if hold else f"Sweep {1 + k // n} / 2",
            25,
            "white",
            True,
            "rm",
        )
        text(d, 1890, 70, f"{(k + 1) / 100:.2f} s", 24, "white", False, "rm")
        for j, color in enumerate(colors):
            x = 20 + 378 * j
            mid = x + 184
            left = x + 24
            right = x + 344
            arr = backdrop(xyz[j, k], rad, ballcam)
            render(
                arr.ctypes.data,
                1280,
                320,
                310,
                1.0,
                160.0,
                26.0,
                xyz[j, k].ctypes.data,
                rad.ctypes.data,
                ballcam.ctypes.data,
                len(balls),
                paint[j].ctypes.data,
            )
            im.paste(Image.fromarray(arr), (mid - 160, 174))
            contact = active[j, k - 3 : k + 1].any(0)
            for m in np.argsort(contact):
                a, b = balls[m, :2] * 1.08 + [mid, 579]
                r = balls[m, -1] * 1.08
                d.ellipse(
                    (a - r, b - r, a + r, b + r),
                    red if contact[m] else "#f4d7a0",
                    "#96672b",
                    2,
                )
            trail = list(map(tuple, pose[j, : k + 1, -1, :2] * 1.08 + [mid, 579]))
            d.line(trail, color, 3)
            a, b = trail[-1]
            d.ellipse((a - 6, b - 6, a + 6, b + 6), color, "white", 1)
            d.ellipse((mid - 3, 576, mid + 3, 582), ink)
            peak = f[j, : k + 1].max()
            text(
                d,
                right,
                719,
                f"{f[j, k]:.2f} N   /   peak {peak:.2f} N",
                22,
                red if peak > 0.8 else color,
                True,
                "rm",
            )
            d.line(traces[j][: k + 1], color, 3)
            xx = traces[j][k][0]
            for a, b in [(740, 820), (863, 911)]:
                d.line((xx, a, xx, b), muted, 1)
            for t, cell in events[j]:
                if t > k:
                    break
                a = left + 320 * (t + 1) / (2 * n)
                b = 867 + 8 * cell
                d.line((a, b - 3, a, b + 3), color, 2)
            text(d, right, 943, f"{work[j, k]:,.0f} mJ", 25, color, True, "rm")
            if hold:
                tag = "Pass" if passed[j] else "Fail"
                info = f"Best   {best[j]:.1f} / min" if best[j] else "No feasible speed"
                text(
                    d,
                    mid,
                    988,
                    f"{tag} {successes[j]}/{16 if j else 1}   •   {info}",
                    21,
                    "#006c55" if passed[j] else red,
                    True,
                    "mm",
                )
            else:
                text(
                    d,
                    mid,
                    988,
                    "Contact" if contact.any() else "Clear",
                    23,
                    red if contact.any() else muted,
                    True,
                    "mm",
                )
        return im

    return frame, n


def recap():
    im = Image.new("RGB", (W, H), pale)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 165), ink)
    text(
        d, 70, 60, "Mechanical work and force-constrained throughput", 54, "white", True
    )
    text(
        d,
        72,
        124,
        "Two paths per layout    /    24 tested speeds    /    0.8 N force limit    /    50 mm/s tendon limit    /    Frozen controllers",
        31,
        "#c7e2ec",
    )
    for col, (key, title) in enumerate(
        [("random", "Random placement"), ("grazing", "Shallow contacts")]
    ):
        stats = np.load(f"build/plot_{key}.npz")
        x = 48 + col * 935
        d.rounded_rectangle((x, 205, x + 890, 843), 18, "white")
        text(d, x + 38, 267, title, 42, ink, True)
        m = len(stats["speed"]) * 2
        text(
            d,
            x + 38,
            319,
            f"{m // 2} layouts   •   {m} path and layout pairs",
            29,
            muted,
        )
        for right, name in [(427, "Work (mJ)"), (630, "Feasible"), (848, "Sweeps/min")]:
            text(d, x + right, 395, name, 29, ink, True, "rm")
        for j, name in enumerate(labels):
            y = 463 + 79 * j
            d.line((x + 38, y - 40, x + 848, y - 40), pale, 2)
            text(d, x + 38, y, name, 34, colors[j], True)
            speeds = stats["speed"][:, :, j]
            for right, val in [
                (427, f"{stats['work'][:, :, j].mean():.1f}"),
                (630, f"{(speeds > 0).sum()} / {m}"),
                (848, f"{speeds.mean():.2f}"),
            ]:
                text(d, x + right, y, val, 35, ink, False, "rm")
    text(
        d,
        64,
        909,
        "Work is the mean positive mechanical input per sweep at 6 s, including failed attempts.",
        32,
        muted,
    )
    text(
        d,
        64,
        970,
        "Throughput averages each pair’s fastest qualifying speed. Pairs with no qualifying speed count as zero.",
        32,
        muted,
    )
    return im


def main():
    preview = "--preview" in sys.argv
    if not preview:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1920x1080",
                "-r",
                "25",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "random.mp4",
            ],
            stdin=subprocess.PIPE,
        )
    for idx, key, name in [
        (20, 0, "Figure eight"),
        (8, 1, "Asymmetric loop"),
        (19, 1, "Asymmetric loop"),
        (45, 1, "Loop   /   Shallow contacts"),
    ]:
        frame, n = scene(idx, key, name)
        if preview:
            frame(n * 2 - 1, True).resize((1280, 720)).save(f"build/preview{idx}.png")
            continue
        for k in range(3, 2 * n, 4):
            proc.stdin.write(frame(k).tobytes())
        still = frame(k, True).tobytes()
        for _ in range(50):
            proc.stdin.write(still)
    if preview:
        recap().resize((1280, 720)).save("build/recap.png")
    else:
        still = recap().tobytes()
        for _ in range(200):
            proc.stdin.write(still)
        proc.stdin.close()
        assert proc.wait() == 0


if __name__ == "__main__":
    main()
