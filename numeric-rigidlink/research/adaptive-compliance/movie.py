"""Presentation with synchronized tip traces and running impulse."""

import ctypes as ct
from functools import lru_cache
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

render = ct.CDLL("./build/render.so").render
P, F, J = ct.c_void_p, ct.c_double, ct.c_int
render.argtypes = [P, J, J, J, F, F, F, P, P, P, J, P]
render.restype = None
ink, muted = "#142e43", "#425d73"
colors = ["#ae4936", "#225da0", "#007667"]
rgb = np.array([[207, 92, 69], [57, 127, 211], [15, 155, 129]], float)


@lru_cache(None)
def font(n, b):
    return ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Times New Roman"
        + (" Bold" if b else "")
        + ".ttf",
        n,
    )


def scene(i):
    z = np.load("build/demo%d.npz" % i)
    a, shape, free, b = [z[k] for k in ("rows", "shape", "free", "ball")]
    az = np.arctan2(b[1], b[0]) + 0.37
    c, s = np.cos(az), np.sin(az)
    u, v = np.cos(0.41), np.sin(0.41)
    cam = np.array([[c, s, 0], [s * v, -c * v, -u], [-s * u, c * u, -v]])
    nodes = np.ascontiguousarray(shape[..., :3] @ cam.T)
    radii = np.ascontiguousarray(shape[0, 0, 0, :, 3])
    sphere = np.r_[cam @ b[:3], b[3]]
    integral = np.cumsum(a[:, :, :, 0], axis=2)
    high = integral.max() * 1.12
    scale = 1.05 * a[:, :, :, 1].max()

    def frame(lap, k, end=False):
        img = Image.new("RGB", (1600, 900), "#edf3f6")
        d = ImageDraw.Draw(img)

        def txt(x, y, t, n=23, col=ink, bold=False, anchor="lm"):
            d.text((x, y), t, font=font(n, bold), fill=col, anchor=anchor)

        d.rectangle((0, 0, 1600, 98), ink)
        txt(34, 33, "Learning to yield on repeated encounters", 40, "white", True)
        txt(
            36,
            75,
            f"Simulation    /    Random site {i + 1}    /    Sphere radius {b[3]:.1f} mm at depth {b[2]:.0f} mm    /    4× speed",
            24,
            "#c6dfeb",
        )
        txt(1558, 36, f"Lap {lap + 1} of 8", 34, "white", True, "rm")
        txt(
            1558,
            75,
            f"{(lap * 600 + k + 1) / 100:.2f} s   /   48 s",
            22,
            "#c6dfeb",
            False,
            "rm",
        )
        for j, title in enumerate(
            ["Passive compliance", "Fixed spiking reflex", "Learning spiking reflex"]
        ):
            x = 25 + j * 520
            col = colors[j]
            d.rounded_rectangle((x, 112, x + 510, 823), 15, fill="white")
            txt(x + 22, 144, title, 31, col, True)
            txt(
                x + 22,
                178,
                [
                    "Circular command only",
                    "Reacts to tendon tension",
                    "Reacts and remembers phase",
                ][j],
                23,
                muted,
            )
            tile = Image.new("RGBA", (250, 312), "white")
            shadow = Image.new("L", tile.size)
            sh = ImageDraw.Draw(shadow)
            pts = nodes[j, lap, k]
            for pt, r in zip([*pts, sphere], [*radii, b[3]]):
                h = 120 + pt[0] + 0.13 * (110 + pt[2])
                w = 24 - pt[1] + 0.13 * (110 + pt[2])
                sh.ellipse((h - r, w - r, h + r, w + r), 48)
            tile.paste(
                ink, (0, 0, *tile.size), shadow.filter(ImageFilter.GaussianBlur(6))
            )
            arr = np.array(tile)
            render(
                arr.ctypes.data,
                1000,
                250,
                312,
                1,
                120,
                24,
                pts.ctypes.data,
                radii.ctypes.data,
                sphere.ctypes.data,
                1,
                rgb[j].ctypes.data,
            )
            img.paste(Image.fromarray(arr), (x + 5, 197))
            txt(x + 377, 212, "Top view   /   +Z", 20, muted, True, "mm")

            def xy(p):
                return (x + 377 + p[0], 353 + p[1])

            def dot(p, r, c, edge="white"):
                h, w = xy(p)
                d.ellipse((h - r, w - r, h + r, w + r), fill=c, outline=edge, width=2)

            dot([0, 0], 118, "#f3f7fa")
            d.line([xy([-110, 0]), xy([110, 0])], "#a7bbc7")
            d.line([xy([0, -110]), xy([0, 110])], "#a7bbc7")
            txt(x + 472, 318, "+X", 17, muted)
            txt(x + 335, 455, "+Y", 17, muted)
            for h in range(0, 600, 12):
                d.line([xy(p) for p in free[h : h + 8, 3:5]], "#8395a1", 2)
            d.line([xy(p) for p in shape[j, lap, k]], "#b0c3cd", 9)
            dot([0, 0], 5, ink)
            dot(b, b[3], "#ffb333", "#be7720")
            d.line([xy(p) for p in a[j, lap, : k + 1, 3:5]], col, 3)
            dot(a[j, lap, k, 3:5], 6, col)
            txt(x + 377, 487, "Dashed = free tip path", 19, muted, False, "mm")
            txt(x + 20, 525, "Contact force", 24, ink, True)
            txt(x + 486, 525, f"{a[j, lap, k, 1]:.2f} N", 25, col, True, "rm")
            left = x + 55
            d.rectangle((left, 550, x + 484, 622), outline=muted)
            txt(left - 6, 554, f"{scale:.1f}", 17, muted, False, "rm")
            txt(left - 6, 618, "0", 17, muted, False, "rm")
            for t in range(7):
                h = left + 429 * t / 6
                d.line((h, 617, h, 622), muted)
                txt(h, 636, str(t) + (" s" if t == 6 else ""), 17, muted, False, "mm")
            d.line(
                [
                    (left + 429 * t / 600, 622 - 72 * f / scale)
                    for t, f in enumerate(a[j, lap, : k + 1, 1])
                ],
                col,
                3,
            )
            h = left + 429 * k / 600
            d.line((h, 550, h, 622), ink)
            txt(x + 20, 668, "Impulse per lap", 24, ink, True)
            txt(x + 486, 668, f"{integral[j, lap, k]:.3f} N·s", 24, col, True, "rm")
            for m in range(8):
                h = x + 52 + 58 * m
                txt(h, 802, str(m + 1), 19, ink, m == lap, "mm")
                if m > lap:
                    continue
                val = integral[j, m, k if m == lap else -1]
                y = 784 - 90 * val / high
                d.rectangle((h - 18, y, h + 18, 784), col)
                txt(h, y - 12, f"{val:.3f}", 17, col, True, "mm")
            d.line((x + 21, 784, x + 485, 784), ink)
        msg = "Only tendon gauges and motor commands enter feedback. Contact force is measured for evaluation."
        if end:
            msg = f"Lap 8   /   Learning reduced impulse by {100 * (1 - integral[2, 7, -1] / integral[0, 7, -1]):.1f}% vs. passive and {100 * (1 - integral[2, 7, -1] / integral[1, 7, -1]):.1f}% vs. fixed reflex."
        txt(800, 861, msg, 26, ink, True, "mm")
        return img

    return frame


if __name__ == "__main__":
    if "--preview" in sys.argv:
        scene(0)(7, 340).resize((960, 540)).save("build/preview.png")
    else:
        with subprocess.Popen(
            "ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 1600x900 -r 20 -i - -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p -movflags +faststart learning.mp4".split(),
            stdin=subprocess.PIPE,
        ) as p:
            for i in [0, 2]:
                frame = scene(i)
                for lap in range(8):
                    for k in range(19, 600, 20):
                        p.stdin.write(frame(lap, k).tobytes())
                hold = frame(7, 599, True).tobytes()
                for _ in range(55):
                    p.stdin.write(hold)
            p.stdin.close()
            if p.wait():
                raise RuntimeError("Video encoding failed")
