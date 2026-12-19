"""Render two 6 s trials at half speed with a peak summary hold."""

import ctypes as ct
from functools import lru_cache
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

render = ct.CDLL("build/render.so").render
P, Int, F = ct.c_void_p, ct.c_int, ct.c_double
render.argtypes = [P, Int, Int, Int, F, F, F, P, P, P, Int, P]
render.restype = None
ink = "#132e44"
muted = "#435d70"
colors = ["#a23c35", "#215ea4", "#007569", "#7448a8"]
pigments = np.array(
    [[205, 87, 73], [52, 127, 205], [15, 153, 133], [143, 95, 198]], float
)


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype(
        "/System/Library/Fonts/Supplemental/Times New Roman"
        + (" Bold" if bold else "")
        + ".ttf",
        size,
    )


def scene(case, number):
    z = np.load("build/" + case + ".npz")
    sg = "commands" in z
    width, height = (2112, 1188) if sg else (1600, 900)
    if sg:
        case = case.removeprefix("sg_")
        commands = z["commands"]

        def variation(values):
            return np.cumsum(
                abs(np.diff(values, axis=1, prepend=values[:, :1])).sum(2), axis=1
            )

        total = variation(commands)
        correction = variation(z["tendons"])
        errors = np.linalg.norm(z["shapes"][:, :, -1, :3] - z["reference"], axis=2)
        rms = np.sqrt(np.cumsum(errors**2, axis=1) / np.arange(1, 601))
    local = "tendons" in z
    if local:
        case = case.removeprefix("local_")
        tendons = z["tendons"]
        ei = z["ei"]
    dual = "loads" in z
    field = "radii" in z
    if field:
        case = case.removeprefix("field_")
        contacts = z["loads"] > 1e-8
    force, pay, spikes = z["force"], z["payout"], z["spikes"]

    # Camera above the mount, pitched toward the hanging arm. Top-view right
    # is +X. At 90 degrees the view is straight down the model's +Z axis.
    def camera(pitch):
        u, v = np.cos(np.radians(pitch)), np.sin(np.radians(pitch))
        return np.array([[1, 0, 0], [0, -v, -u], [0, u, -v]])

    angle = np.radians(-28 if dual else 30)
    c, s = np.cos(angle), np.sin(angle)
    cam = camera(24) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    xyz = np.ascontiguousarray(z["shapes"][:, :, :, :3] @ cam.T)
    radius = np.ascontiguousarray(z["shapes"][0, 0, :, 3])
    centers = np.atleast_2d(z["center"])
    radii = z["radii"] if field else np.full(len(centers), 14.0)
    balls = np.ascontiguousarray(np.column_stack((centers @ cam.T, radii)))
    title_path = {"eight": "Figure eight", "loop": "Asymmetric loop"}.get(case)
    panels = (
        [
            ("Free motion", "Unobstructed reference"),
            ("Feedback off", "Passive compliance"),
            ("Feedback on", "Simulated sensory LIF + E–I"),
        ]
        if dual
        else [
            ("Feedback off", "Passive compliance"),
            ("Feedback on", "Floating-point LIF"),
            ("Feedback on  /  Loihi 1", "Recorded sensory spikes"),
        ]
    )
    peaks = force.max(axis=1)
    movement = np.argwhere(z["movement"])
    if sg:
        panels = [
            ("Shared E–I", "Directional mixer"),
            ("Local E–I", "Fixed weights"),
            ("Six sensory cells", "Direct release"),
            ("Surrogate-trained E–I", "Inhibition = 0"),
        ]
        subtitle = "Simulation only    •    Six spheres    •    Dashed line = free motion    •    S  sensory     E  excitatory     I  inhibitory"
        summary_text = "Cycle complete    •    Tracking is measured against free motion    •    Travel sums all six tendon commands"
    elif local:
        panels = [
            ("Feedback off", "Passive"),
            ("Shared E–I", "Directional mixer"),
            ("Local E–I", "Tendon-specific"),
        ]
        subtitle = "Simulated LIF    •    Dashed path = free motion    •    Red spheres = contact    •    Bars = tendon release"
        summary_text = "Peak summed load     " + "      ".join(
            f"{n}  {p:.3f} N" for n, p in zip(("Off", "Shared", "Local"), peaks)
        )
    elif field:
        summary_text = f"Peak total load     {peaks[1]:.2f} N  →  {peaks[2]:.2f} N      •      {100 * (1 - peaks[2] / peaks[1]):.1f}% reduction with simulated LIF feedback"
        subtitle = "Simulated LIF    •    Six spheres at five heights    •    Radii 9–16 mm    •    Red marks contact in the top view"
    elif dual:
        pair = z["loads"].max(axis=1)
        a, b = 100 * (1 - pair[2] / pair[1])
        summary_text = f"Peak force reduction with feedback      Sphere A   {a:.1f}%       Sphere B   {b:.1f}%"
        subtitle = "Simulation only    •    Two fixed spheres, radius 14 mm    •    Shared LIF rhythm and path-specific readout"
    else:
        reduction = 100 * (1 - peaks[1:] / peaks[0])
        summary_text = f"Peak force reduction vs. feedback off      Software   {reduction[0]:.1f}%       Loihi-assisted   {reduction[1]:.1f}%"
        subtitle = "Simulated arm    •    14 mm radius sphere    •    Host CPG and E–I reflex    •    Loihi 1 runs sensory cells only"

    # Top view from the mount. Keep the horizontal axis aligned with the 3D view.
    top_cam = np.diag([1, -1]) @ camera(90)[:2, :2]
    shapes = z["shapes"]
    plan = shapes[:, :, :, :2] @ top_cam.T
    free = z["reference"][:, :2] @ top_cam.T
    spheres = centers[:, :2] @ top_cam.T
    deviation = np.linalg.norm(plan[:, :, -1] - free, axis=-1)

    def top_view(j, k):
        # Two-times supersampling keeps the trajectory legible at slide scale.
        tile = Image.new("RGB", (480, 480), "white")
        draw = ImageDraw.Draw(tile)

        def xy(p):
            return tuple(240 + 2.14 * p)

        def disk(p, r, color, outline=None):
            x, y = xy(p)
            draw.ellipse(
                (x - r, y - r, x + r, y + r), fill=color, outline=outline, width=3
            )

        disk(np.zeros(2), 231, "#f4f8fa")
        # Both axes use the same millimetre scale. Put the arrowheads
        # beyond the tip trace so neither can be mistaken for the tip.
        for axis, name in enumerate(("+X", "+Y")):

            def pt(d, offset=0):
                p = (240 + d, 240 + offset)
                return p if axis == 0 else p[::-1]

            draw.line([pt(-226), pt(0)], "#a1b2bf", 2)
            draw.line([pt(0), pt(222)], muted, 3)
            for tick in (-107, 107):
                draw.line([pt(tick, -7), pt(tick, 7)], muted, 3)
            draw.polygon([pt(231), pt(211, -9), pt(211, 9)], ink)
            draw.text(
                pt(212, -84),
                name,
                font=font(36, True),
                fill=ink,
                anchor="mm",
                stroke_width=3,
                stroke_fill="white",
            )
        for i in range(0, 600, 12):
            draw.line([xy(p) for p in free[i : i + 8]], "#758898", 4)
        arm = plan[j, k]
        for i in range(20):
            draw.line(
                [xy(arm[i]), xy(arm[i + 1])],
                "#c6d4df",
                round(2.14 * (radius[i] + radius[i + 1])),
            )
            disk(arm[i], radius[i] * 2.14, "#c6d4df")
        draw.line([xy(p) for p in arm], muted, 3)

        for h, sphere in enumerate(spheres):
            if dual and not local and j == 0:
                continue
            lit = field and contacts[j, k, h]
            disk(
                sphere,
                radii[h] * 2.14,
                "#eb5345" if lit else "#ffb435",
                "#872225" if lit else "#ae6516",
            )
            if dual:
                draw.text(
                    xy(
                        sphere
                        + np.array(
                            [
                                (-17, -16),
                                (17, 16),
                                (-18, 14),
                                (17, -14),
                                (-15, 17),
                                (-5, -20),
                            ][h]
                            if field
                            else [-22, -16]
                            if h == 0
                            else [21, 17]
                        )
                    ),
                    "ABCDEF"[h],
                    font=font(28 if field else 36, True),
                    fill=ink,
                    anchor="mm",
                    stroke_width=3,
                    stroke_fill="white",
                )
        draw.line([xy(p) for p in plan[j, : k + 1, -1]], colors[j], 7)
        if deviation[j, k] > 5:
            draw.line([xy(free[k]), xy(arm[-1])], muted, 3)
            disk(free[k], 8, "white", muted)
        disk(arm[0], 9, ink, "white")
        draw.text(
            (216, 211),
            "O",
            font=font(32, True),
            fill=ink,
            anchor="mm",
            stroke_width=3,
            stroke_fill="white",
        )
        disk(arm[-1], 13, colors[j], "white")
        return tile.resize((240, 240), Image.Resampling.LANCZOS)

    def backdrop(nodes, w, h, ox, oy, sc, count):
        # Project both objects onto a diffuse backdrop behind the motion envelope.
        mask = Image.new("L", (w, h))
        shadow = ImageDraw.Draw(mask)

        def cast(p):
            return (
                ox + sc * (p[0] + 0.18 * (115 + p[2])),
                oy - sc * (p[1] - 0.15 * (115 + p[2])),
            )

        for i, p in enumerate(nodes):
            a, b = cast(p)
            r = sc * radius[i]
            if i:
                shadow.line([cast(nodes[i - 1]), (a, b)], 44, round(2 * r))
            shadow.ellipse((a - r, b - r, a + r, b + r), 44)
        for ball in balls[:count]:
            a, b = cast(ball)
            r = sc * ball[3]
            shadow.ellipse((a - r, b - r, a + r, b + r), 68)
        base = Image.new("RGBA", (w, h), "white")
        base.paste(ink, (0, 0, w, h), mask.filter(ImageFilter.GaussianBlur(6)))
        return np.array(base)

    def frame(k, summary=False):
        img = Image.new("RGB", (width, height), "#edf2f5")
        d = ImageDraw.Draw(img)

        def label(x, y, a, n=24, col=ink, b=False, anchor="lm"):
            d.text((x, y), a, font=font(n, b), fill=col, anchor=anchor)

        d.rectangle((0, 0, width, 94), ink)
        label(
            36,
            32,
            "Reactive compliance   /   "
            + (title_path or case.split("_")[0].capitalize() + " contact"),
            40,
            "white",
            True,
        )
        label(
            38,
            72,
            summary_text if summary else subtitle,
            23,
            "#c5dae7",
        )
        label(width - 38, 32, f"{k / 100:.2f} s   /   6.00 s", 30, "white", True, "rm")
        label(
            width - 38,
            71,
            f"Trial {number} of 2    •    Half speed",
            22,
            "#c5dae7",
            False,
            "rm",
        )
        for j, (title, desc) in enumerate(panels):
            x = (22 if sg else 26) + j * 520
            col = colors[j]
            d.rounded_rectangle((x, 110, x + 506, 819), 14, fill="white")
            label(x + 21, 140, title, 31, col, True)
            if field and (j or local):
                names = " + ".join(
                    name for name, hit in zip("ABCDEF", contacts[j, k]) if hit
                )
                desc = (
                    (desc if local else ("Passive" if j == 1 else "Sensory LIF + E–I"))
                    + "   •   "
                    + ("Contact  " + names if names else "No contact")
                )
            label(x + 22, 174, desc, 23, muted)
            w, h = 260, 348
            sc = 1.09
            ox, oy = 130, 30
            count = 0 if dual and not local and j == 0 else len(balls)
            arr = backdrop(xyz[j, k], w, h, ox, oy, sc, count)
            render(
                arr.ctypes.data,
                4 * w,
                w,
                h,
                sc,
                ox,
                oy,
                xyz[j, k].ctypes.data,
                radius.ctypes.data,
                balls.ctypes.data,
                count,
                pigments[j].ctypes.data,
            )
            img.paste(Image.fromarray(arr), (x + 5, 186))
            # Project the world basis from the actual mounting point.
            base = np.array([x + 5 + ox, 186 + oy])
            for index, name in enumerate(("+X", "+Y", "+Z")):
                vec = cam[:2, index] * [1, -1]
                unit = vec / np.linalg.norm(vec)
                normal = np.array([-unit[1], unit[0]])
                end = base + vec * 72
                d.line([tuple(base), tuple(end)], "white", 5)
                d.line([tuple(base), tuple(end)], ink, 3)
                d.polygon(
                    [
                        tuple(end),
                        tuple(end - 9 * unit + 4 * normal),
                        tuple(end - 9 * unit - 4 * normal),
                    ],
                    ink,
                )
                pos = end + 18 * unit if index != 2 else end + [24, 0]
                d.text(
                    tuple(pos),
                    name,
                    font=font(18, True),
                    fill=ink,
                    anchor="mm",
                    stroke_width=2,
                    stroke_fill="white",
                )
            d.ellipse((*tuple(base - 4), *tuple(base + 4)), fill=ink, outline="white")
            img.paste(top_view(j, k), (x + 262, 218))
            label(x + 382, 204, "Top view  ·  along +Z", 20, ink, True, "mm")
            if local:
                label(x + 382, 466, "Release (mm)   ·   T1–T6", 18, ink, True, "mm")
                for i, p in enumerate(tendons[j, k]):
                    xx = x + 284 + 39 * i
                    d.rectangle((xx - 12, 481, xx + 12, 511), "#e4edf2")
                    if p > 0.01:
                        d.rectangle((xx - 12, 511 - 30 * p / 6, xx + 12, 511), col)
                    label(xx, 524, f"{p:.1f}", 17, ink, False, "mm")
            else:
                for i in range(3):
                    d.line((x + 280 + i * 10, 473, x + 285 + i * 10, 473), "#758898", 2)
                label(x + 318, 473, "Unobstructed", 20, muted)
                d.line((x + 280, 497, x + 305, 497), col, 3)
                label(x + 318, 497, "Tip path", 20, col)
                label(
                    x + 382,
                    524,
                    f"XY offset   {deviation[j, k]:.1f} mm",
                    20,
                    ink,
                    True,
                    "mm",
                )
            label(x + 18, 551, f"Force   {force[j, k]:.2f} N", 25, ink, True)
            label(
                x + 485,
                551,
                f"Peak   {force[j, : k + 1].max():.2f} N",
                25,
                col,
                True,
                "rm",
            )
            left, right = x + 60, x + 480
            top, bot = 583, 679

            def X(i):
                return left + 420 * i / 600

            def Y(a):
                if field:
                    return bot - (96 if case == "eight" else 48) * a
                return bot - (120 if case == "eight" else 48 if dual else 38.4) * a

            for a in (
                ([0, 0.5, 1] if field else [0, 0.4, 0.8])
                if case == "eight"
                else range(3)
            ):
                yy = Y(a)
                d.line((left, yy, right, yy), "#dee6ea")
                label(left - 10, yy, str(a), 19, muted, False, "rm")
                for xx, dx in [(left, 6), (right, -6)]:
                    d.line((xx, yy, xx + dx, yy), ink)
            for i in range(7):
                xx = X(i * 100)
                for yy, dy in [(top, 5), (bot, -5)]:
                    d.line((xx, yy, xx, yy + dy), ink)
                label(
                    xx,
                    bot + 16,
                    str(i) + (" s" if i == 6 else ""),
                    18,
                    muted,
                    False,
                    "mm",
                )
            d.line([(X(i), Y(a)) for i, a in enumerate(force[j, : k + 1])], col, 3)
            d.rectangle((left, top, right, bot), outline=ink)
            d.line((X(k), top, X(k), bot), muted)
            if sg and j in (0, 2):
                label(x + 20, 731, "Sensory spikes", 22, muted, True)
                for r in range(6):
                    yy = 756 + 9 * r
                    d.line((left, yy, right, yy), "#dfe8ed")
                    for i in np.flatnonzero(spikes[j, : k + 1, r]):
                        d.line((X(i), yy - 3, X(i), yy + 3), col, 2)
                d.line((X(k), 752, X(k), 805), muted)
            elif (sg and j in (1, 3)) or (not sg and local and j == 2):
                eir = ei[j] if sg else ei
                for band, (name, train, color) in enumerate(
                    [
                        ("S", spikes[j if sg else 1], col),
                        ("E", eir[:, :6], "#bd5120"),
                        ("I", eir[:, 6:], "#623ea0"),
                    ]
                ):
                    yy = 728 + 31 * band
                    label(x + 22, yy, name, 21, color, True)
                    for r in range(6):
                        y = yy - 10 + 4 * r
                        d.line((left, y, right, y), "#e2ebf0")
                        for i in np.flatnonzero(train[: k + 1, r]):
                            d.rectangle((X(i) - 2, y - 2, X(i) + 2, y + 2), color)
                d.line((X(k), 714, X(k), 805), muted)
            elif local and not j:
                label(x + 20, 733, "Local raster key    ·    rows T1–T6", 22, ink, True)
                for n, (name, color) in enumerate(
                    [
                        ("S   Sensory", "#007569"),
                        ("E   Excitatory", "#bd5120"),
                        ("I   Inhibitory", "#623ea0"),
                    ]
                ):
                    label(x + 20 + 160 * n, 773, name, 21, color, True)
            else:
                label(
                    x + 19,
                    732,
                    "Sensory spikes"
                    if j == 2 or (j and (local or not dual))
                    else "Reflex disabled",
                    22,
                    muted,
                    True,
                )
                label(
                    right,
                    732,
                    f"Max release   {pay[j, k]:.2f} mm"
                    if local
                    else f"Payout   {pay[j, k]:.2f} mm",
                    22,
                    col,
                    False,
                    "rm",
                )
                if j == 2 or (j and (local or not dual)):
                    for r in range(6):
                        yy = 756 + 9 * r
                        d.line((left, yy, right, yy), "#dfe8ed")
                        for i in np.flatnonzero(spikes[j - 1, : k + 1, r]):
                            d.line((X(i), yy - 3, X(i), yy + 3), col, 2)
                    d.line((X(k), 752, X(k), 805), muted)
                else:
                    label(x + 20, 778, "No active tendon release", 23, muted)
            if sg:
                d.rounded_rectangle((x, 910, x + 506, 1165), 14, fill="white")
                label(x + 18, 940, "Cumulative comparison", 26, ink, True)
                for row, (name, values, limit) in enumerate(
                    [
                        ("Tendon travel", total, 400),
                        ("Reflex travel", correction, 160),
                        ("3D tracking RMS", rms, 30),
                    ]
                ):
                    yy = 984 + row * 63
                    val = values[j, k]
                    label(x + 20, yy, name, 23, muted)
                    label(x + 482, yy, f"{val:.2f} mm", 24, col, True, "rm")
                    d.rectangle((x + 21, yy + 19, x + 482, yy + 29), "#edf2f5")
                    d.rectangle(
                        (x + 21, yy + 19, x + 21 + 461 * min(1, val / limit), yy + 29),
                        col,
                    )
        # One shared 400 Hz raster. Include all four ticks of the current
        # 100 Hz command bin, matching the end-of-bin command convention.
        label(36, 843, "Movement spikes", 25, ink, True)
        label(36, 873, "Shared CPG  ·  120 cells", 21, muted)
        left, right = 320, width - 62
        top, bot = 831, 879
        d.rectangle((left, top, right, bot), fill="white", outline=muted)
        for i in range(7):
            x = left + (right - left) * i / 6
            if i in range(1, 6):
                d.line((x, top, x, bot), "#d1dce5")
            label(x, 890, f"{i} s", 17, muted, False, "mm")
        label(left - 10, top + 5, "120", 17, muted, False, "rm")
        label(left - 10, bot - 5, "1", 17, muted, False, "rm")
        for tick, cell in movement:
            if tick >= 4 * (k + 1):
                break
            x = left + (right - left) * tick / 2400
            y = bot - 4 - (bot - top - 8) * cell / 119
            d.line((x, y - 3, x, y + 3), "#513797", 4)
        cursor = left + (right - left) * (k + 1) / 600
        d.line((cursor, top, cursor, bot), "#b3640b", 2)
        return img

    return frame


if __name__ == "__main__":
    sg = "--sg" in sys.argv
    local = "--local" in sys.argv
    field = "--field" in sys.argv
    dual = "--paths" in sys.argv
    scenes = (
        [scene("sg_eight", 1), scene("sg_loop", 2)]
        if sg
        else [scene("local_eight", 1), scene("local_loop", 2)]
        if local
        else [scene("field_eight", 1), scene("field_loop", 2)]
        if field
        else [scene("eight", 1), scene("loop", 2)]
        if dual
        else [scene("distal_93", 1), scene("middle_42", 2)]
    )
    if "--preview" in sys.argv:
        scenes[0](307).resize((960, 540)).save("build/check.png")
    else:
        with subprocess.Popen(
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
                "2112x1188" if sg else "1600x900",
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
                "surrogate.mp4"
                if sg
                else "local.mp4"
                if local
                else "field.mp4"
                if field
                else "paths.mp4"
                if dual
                else "reactive.mp4",
            ],
            stdin=subprocess.PIPE,
        ) as proc:
            for frame in scenes:
                for k in range(0, 600, 2):
                    proc.stdin.write(frame(k).tobytes())
                hold = frame(599, True).tobytes()
                for _ in range(60):
                    proc.stdin.write(hold)
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
