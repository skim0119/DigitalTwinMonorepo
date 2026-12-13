"""Animate the first accepted layout for each protocol using recorded weights."""

from movie import font, render, ink, muted, rgb
import sys
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

green = "#007366"
purple = "#6743a4"
red = "#bc4d35"
gold = "#bd6400"
tasks = {
    "move": "One sphere moves after lap 6",
    "three": "Three spheres around the circle",
    "pair": "Two contacts at different depths",
}


def scene(task):
    data = [np.load(f"build/{task}_{m}.npz") for m in ("passive", "original", "forget")]
    z = data[-1]
    rows, shape, free, balls = [z[k] for k in ("rows", "nodes", "free", "scene")]
    n = len(rows)
    w = np.stack([q["weights"] for q in data[1:]]).astype(float)
    impulse = np.stack([q["rows"][:, :, 0].cumsum(1) for q in data])
    upper = impulse.max() * 1.08
    az = 0.35 if task in ("pair", "failure") else 0.04
    c, s = np.cos(az), np.sin(az)
    u, v = np.cos(0.40), np.sin(0.40)
    cam = np.array([[c, s, 0], [s * v, -c * v, -u], [-s * u, c * u, -v]])
    nodes = np.ascontiguousarray(shape[..., :3] @ cam.T)
    radii = np.ascontiguousarray(shape[0, 0, :, 3])

    def frame(lap, k):
        img = Image.new("RGB", (1600, 900), "#ecf2f6")
        d = ImageDraw.Draw(img)

        def txt(x, y, t, size=23, col=ink, b=False, anchor="lm"):
            d.text((x, y), t, font=font(size, b), fill=col, anchor=anchor)

        d.rectangle((0, 0, 1600, 99), ink)
        txt(34, 34, tasks[task], 41, "white", True)
        txt(
            36,
            74,
            "Simulated arm    /    6 s per revolution    /    Tendon gauges drive learning    /    4× playback",
            23,
            "#d1e4ec",
        )
        txt(1560, 35, f"Lap {lap + 1} of {n}", 34, "white", True, "rm")
        txt(
            1560,
            74,
            ("Site A" if lap < 6 else "Site B")
            if task == "move"
            else ("Sites A, B and C" if task == "three" else "Sites A and B"),
            24,
            "#ffd18a",
            True,
            "rm",
        )
        for box in [(24, 118, 718, 594), (737, 118, 1576, 594), (24, 610, 1576, 876)]:
            d.rounded_rectangle(box, 16, "white")
        txt(49, 154, "Arm with local forgetting", 30, green, True)
        txt(536, 155, "Top view   /   +Z", 22, muted, True, "mm")
        ids = np.flatnonzero(balls[lap, :, 3])
        active = balls[lap, ids]
        spheres = np.ascontiguousarray(
            np.column_stack((active[:, :3] @ cam.T, active[:, 3]))
        )
        sc = 1.22
        tile = Image.new("RGBA", (337, 372), "white")
        shadow = Image.new("L", tile.size)
        sh = ImageDraw.Draw(shadow)
        pts = nodes[lap, k]
        for p, r in zip([*pts, *spheres], [*radii, *spheres[:, 3]]):
            x = 158 + sc * p[0] + 0.13 * (115 + p[2])
            y = 27 - sc * p[1] + 0.13 * (115 + p[2])
            r *= sc
            sh.ellipse((x - r, y - r, x + r, y + r), 48)
        tile.paste(ink, (0, 0, *tile.size), shadow.filter(ImageFilter.GaussianBlur(6)))
        arr = np.array(tile)
        render(
            arr.ctypes.data,
            337 * 4,
            337,
            372,
            sc,
            158,
            27,
            pts.ctypes.data,
            radii.ctypes.data,
            spheres.ctypes.data,
            len(active),
            rgb[2].ctypes.data,
        )
        img.paste(Image.fromarray(arr), (32, 179))

        def xy(q):
            return (539 + 1.39 * q[0], 350 + 1.39 * q[1])

        def dot(q, r, color, edge):
            x, y = xy(q)
            d.ellipse((x - r, y - r, x + r, y + r), color, edge, 2)

        dot([0, 0], 162, "#f1f6f9", "white")
        for a, b in [((-110, 0), (110, 0)), ((0, -110), (0, 110))]:
            d.line((xy(a), xy(b)), "#a1b6c3", 1)
        txt(680, 318, "+X", 17, muted)
        txt(503, 499, "+Y", 17, muted)
        for t in range(0, 600, 12):
            d.line([xy(q) for q in free[t : t + 8, 3:5]], "#899dab", 2)
        if task == "move" and lap >= 6:
            old = balls[0, 0]
            dot(old, 1.39 * old[3], None, "#87929d")
            txt(*xy(old), "A", 20, muted, True, "mm")
        d.line([xy(q) for q in shape[lap, k]], "#a8bdcb", 13)
        dot([0, 0], 5, ink, "white")
        txt(519, 337, "O", 18, ink, True)
        for idx, q in zip(ids, active):
            dot(q, 1.39 * q[3], "#ffbb47", "#bf6816")
            txt(*xy(q), "ABC"[idx], 18, ink, True, "mm")
        d.line([xy(q) for q in rows[lap, : k + 1, 3:5]], green, 4)
        dot(rows[lap, k, 3:5], 7, green, "white")
        txt(47, 564, f"Contact   {rows[lap, k, 1]:.2f} N", 24, ink, True)
        txt(539, 536, "Dashed circle = free motion", 20, muted, False, "mm")
        txt(
            539,
            564,
            "Hollow A = previous site"
            if task == "move" and lap >= 6
            else "Orange = current obstacle",
            20,
            muted,
            False,
            "mm",
        )
        txt(766, 153, "Synaptic weights by movement phase", 30, ink, True)
        txt(768, 190, "Positive pulls inward", 22, green, True)
        txt(1000, 190, "Negative bends outward", 22, purple, True)
        left, right = 835, 1541
        for j, title in enumerate(("Original learning rule", "Local forgetting")):
            top = 240 + 172 * j
            txt(769, top - 16, title, 23, ink, True)
            for offset, suffix in [(-50, "+120"), (0, "0"), (50, "−120")]:
                txt(left - 12, top + 55 + offset, suffix, 18, muted, False, "rm")
            d.rectangle((left, top, right, top + 110), outline="#acbeca")
            d.line((left, top + 55, right, top + 55), "#94a9b8")
            for h, val in enumerate(w[j, lap, k]):
                x = left + (h + 0.5) * (right - left) / 120
                if val:
                    d.line(
                        (x, top + 55, x, top + 55 - val * 50 / 120),
                        green if val > 0 else purple,
                        5,
                    )
            x = left + (k + 1) * (right - left) / 600
            d.line((x, top, x, top + 110), gold, 2)
            for h in range(7):
                x = left + h * (right - left) / 6
                d.line((x, top + 110, x, top + 105), ink)
                txt(x, top + 126, str(h) + " s", 18, muted, False, "mm")
        txt(
            1154,
            572,
            "120 CPG synapses    /    Orange cursor = current phase",
            21,
            muted,
            False,
            "mm",
        )
        txt(49, 644, "Contact impulse per lap  (N·s)", 28, ink, True)
        left, right = 106, 1542
        for j, (name, col) in enumerate(
            [("Passive", red), ("Original", purple), ("Forgetting", green)]
        ):
            txt(665 + 287 * j, 644, f"{name}   {impulse[j, lap, k]:.3f}", 23, col, True)
        for tick in range(3):
            h = 832 - 73 * tick
            txt(left - 10, h, f"{upper * tick / 2:.2f}", 18, muted, False, "rm")
            d.line((left, h, right, h), "#d3dee6")
        step = (right - left) / n
        if task == "move":
            x = left + step * 6
            d.line((x, 674, x, 833), gold, 2)
            txt(x, 678, " A → B ", 19, gold, True, "mm")
        for t in range(n):
            x = left + (t + 0.5) * step
            txt(x, 851, str(t + 1), 20, ink, t == lap, "mm")
            if t <= lap:
                for j, col in enumerate((red, purple, green)):
                    val = impulse[j, t, k if t == lap else -1]
                    h = x + (j - 1) * step * 0.235
                    if val > 0:
                        d.rectangle(
                            (
                                h - step * 0.105,
                                832 - 146 * val / upper,
                                h + step * 0.105,
                                832,
                            ),
                            col,
                        )
        return img

    return n, frame


if __name__ == "__main__":
    if "--preview" in sys.argv:
        scene("move")[1](8, 508).resize((960, 540)).save("build/weight.png")
    else:
        filename = "synapses.mp4"
        if "--failure" in sys.argv:
            filename = "failure.mp4"
            tasks = {"failure": "Failure case   /   Lower peak, longer contact"}
        with subprocess.Popen(
            "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1600x900 -r 20 -i - -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart".split()
            + [filename],
            stdin=subprocess.PIPE,
        ) as proc:
            for task in tasks:
                n, frame = scene(task)
                for lap in range(n):
                    for k in range(19, 600, 20):
                        buf = frame(lap, k).tobytes()
                        proc.stdin.write(buf)
                    if lap == n - 1 or (task == "move" and lap == 5):
                        for _ in range(30):
                            proc.stdin.write(buf)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("encoding failed")
