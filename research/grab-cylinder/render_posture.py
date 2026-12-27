"""Render archived terminal poses. Only the viewpoint changes in the orbit."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from render_batch import BG, Renderer, native
from rig_plan import scene
from policy import NEWTONS_PER_KGF
from posture import held

INK = "#132d45"
SLATE = "#4a647a"
TEAL = "#00695d"
RULE = "#beced9"
WIDTH = 1600
HEIGHT = 560


@lru_cache
def font(size, bold=False):
    for name in ("Arial Bold.ttf" if bold else "Arial.ttf",
                 "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def text(image, xy, label, size, bold=False, color=INK, anchor="lm"):
    ImageDraw.Draw(image).text(xy, label, fill=color, font=font(size, bold), anchor=anchor)


class Hold:
    def __init__(self, data, draw):
        self.data = data
        self.target = scene(data["cfg"], data["geom"])
        self.render = Renderer(self.target, np.array([data.get("audit", data)["pose"]]), draw)
        self.mesh = self.render.geometry(0)
        self.radius = self.target.radius_mm
        self.peak = max(data["force_n"]) / NEWTONS_PER_KGF
        self.report = data["audit"]["hold"] if "audit" in data else data["report"]

    def overview(self, azimuth, ss, orbit):
        tilt = 67
        a, b = np.radians([tilt, azimuth])
        u = np.array([-np.sin(b), np.cos(b), 0])
        v = np.array([np.cos(b) * np.cos(a), np.sin(b) * np.cos(a), -np.sin(a)])
        extent = (self.mesh[:, :6].reshape(-1, 3) - self.render.center) @ np.stack([u, v]).T
        radii = self.mesh[:, 6:8].reshape(-1, 1)
        lo, hi = (extent - radii).min(0), (extent + radii).max(0)
        center = (lo + hi) / 2
        scale = min(396 / (hi[0] - lo[0]), 404 / (hi[1] - lo[1]))
        if orbit:
            scale = 1.42
            center = (-0.42 * self.render.center) @ np.stack([u, v]).T
        return self.render.view(self.mesh, tilt, azimuth, center, scale, (420, 432), ss, True)

    def panel(self, angle, orbit):
        image = Image.new("RGB", (WIDTH // 2, HEIGHT), BG)
        image.paste(self.overview(angle, 1 if orbit else 3, orbit), (10, 70))
        direction = "Clockwise" if self.data["sign"] < 0 else "Counterclockwise"
        text(image, (32, 42), direction, 31, True)
        r = self.report
        full = held(r)
        color = TEAL if full else "#a14716"
        text(image, (765, 42), f'{r["turn"]:.1f}°  ·  {"Held" if full else "Attempt"}',
             28, True, color, "rm")
        crop = self.render.view(self.mesh, 0, 0, (0, 0), 134 / (self.radius + 26),
                                (316, 316), 2)
        image.paste(crop, (450, 111))
        text(image, (608, 457), "Along the axis from the tip", 20, color=SLATE, anchor="mm")
        text(image, (400, 528),
             f'{r["links"]} loaded links     ·     {r["drift_mm"]:.2f} mm drift     ·     '
             f'{self.peak:.2f} kgf peak tendon', 23, color=SLATE, anchor="mm")
        return image


def row(name, pair, angle, orbit=False):
    image = Image.new("RGB", (WIDTH, HEIGHT + 66), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 65), fill="#e2ecf2")
    c = pair[0].target
    text(image, (32, 33), name.replace("_", " ").title(), 30, True)
    label = f"Radius {c.radius_mm:g} mm     /     Length {c.height_mm:g} mm"
    text(image, (WIDTH - 32, 33), label, 24, color=SLATE, anchor="rm")
    for i, view in enumerate(pair):
        image.paste(view.panel(angle, orbit), (i * WIDTH // 2, 66))
    draw.line((800, 87, 800, HEIGHT + 42), fill=RULE, width=2)
    return image


def summary(folder, cases):
    with (folder / "holds.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["case", "winding", "radius_mm", "length_mm", "center_mm", "axis",
                        "hold_s", "turn_deg_min", "loaded_links_min", "drift_mm",
                        "peak_overlap_mm", "min_separation_mm", "pass_final_second",
                        "turn_deg_min_2.2_to_8s", "links_min_2.2_to_8s",
                        "drift_mm_2.2_to_8s", "zero_load_turn_deg_min_final_second",
                        *[f"guide_{60*i}_kgf" for i in range(6)]])
        for name, pair in cases:
            for h in pair:
                r = h.report
                geom = h.data["geom"]
                audit = h.data.get("audit", {})
                span = audit.get("sustained", {})
                table.writerow([name, "CW" if h.data["sign"] < 0 else "CCW", h.radius,
                                h.target.height_mm, geom["center_mm"], geom["axis"],
                                8 if "audit" in h.data else 3.2, r["turn"], r["links"],
                                r["drift_mm"], r["overlap_mm"], r["nonlocal_gap_mm"], held(r),
                                span.get("turn"), span.get("links"), span.get("drift_mm"),
                                audit.get("passive", {}).get("turn"),
                                *(np.array(h.data["force_n"]) / NEWTONS_PER_KGF).round(3)])


def release_sheet(folder, cases, draw):
    image = Image.new("RGB", (WIDTH, 178 + 236 * 2 * len(cases)), BG)
    text(image, (32, 43), "Unwrapping under decreasing tendon tension", 38, True)
    text(image, (32, 91), "Each stage retains the previous material state. Angles show the loaded arc over the last 0.5 s of each unloading stage.",
         22, color=SLATE)
    for i, label in enumerate(["8 s hold", "Step 1", "Step 2", "Step 3", "Step 4", "Zero tension"]):
        text(image, (366 + 222 * i, 144), label, 24, True, anchor="mm")
    for j, (name, pair) in enumerate(cases):
        for k, h in enumerate(pair):
            y = 176 + (2 * j + k) * 236
            ImageDraw.Draw(image).line((32, y, WIDTH - 32, y), fill=RULE)
            text(image, (32, y + 82), name.title(), 27, True)
            text(image, (32, y + 120), "CW" if k == 0 else "CCW", 24, color=SLATE)
            steps = [dict(pose=h.data["audit"]["pose"], report=h.report), *h.data["audit"]["unload"]]
            visual = Renderer(h.target, np.array([s["pose"] for s in steps]), draw)
            for i, step in enumerate(steps):
                x = 366 + 222 * i
                crop = visual.view(visual.geometry(i), 0, 0, (0, 0), 83 / (h.radius + 26), (188, 180), 2)
                image.paste(crop, (x - 94, y + 11))
                r = step["report"]
                value = r["turn"]
                text(image, (x, y + 212), f"{value:.0f}°" if abs(value) >= 0.5 else "0°",
                     21, True, TEAL if value > 180 else SLATE, "mm")
    image.save(folder / "unwrapping.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    draw = native()
    cases = []
    for path in sorted(folder.glob("*--1.json")):
        name = path.name[:-8]
        pair = [Hold(json.loads((folder / f"{name}-{s:+}.json").read_text()), draw)
                for s in (-1, 1)]
        cases.append((name, pair))
    if not cases:
        parser.error("Expected paired CW and CCW results")
    summary(folder, cases)
    audited = all("audit" in h.data for _, pair in cases for h in pair)
    if audited:
        release_sheet(folder, cases, draw)
    sheet = Image.new("RGB", (WIDTH, 132 + (HEIGHT + 66) * len(cases)), BG)
    text(sheet, (32, 43), "Tendon-supported cylinder grasps", 42, True)
    text(sheet, (WIDTH - 32, 43), "Newton / Warp    ·    VFP    ·    240 Hz", 24, color=SLATE, anchor="rm")
    duration = 8 if audited else 3.2
    text(sheet, (32, 96), f"Pre-positioned arm   /   {duration} s at constant tension   /   Minimum loaded arc and link count over the final second",
         25, color=SLATE)
    for i, (name, pair) in enumerate(cases):
        frame = row(name, pair, {"upright": -82, "inclined": -110, "horizontal": -30}.get(name, -50))
        frame.save(folder / f"{name}.png")
        sheet.paste(frame, (0, 132 + i * (HEIGHT + 66)))
    sheet.save(folder / "holds.png")
    if args.video:
        def frame(i):
            name, pair = cases[i // 144]
            im = Image.new("RGB", (WIDTH, 720), BG)
            im.paste(row(name, pair, -60 + 360 * (i % 144) / 144, True), (0, 0))
            text(im, (32, 674), "Newton / Warp     ·     Simulated hold     ·     Camera orbit", 26, True)
            text(im, (1568, 674), "Fixed posture   /   No approach simulated", 23, color=SLATE, anchor="rm")
            return im.tobytes()

        cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1600x720", "-r", "24", "-i", "-", "-an", "-c:v", "libx264",
               "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(folder / "orbit.mp4")]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder, ThreadPoolExecutor(4) as pool:
            for start in range(0, len(cases) * 144, 12):
                for raw in pool.map(frame, range(start, start + 12)):
                    encoder.stdin.write(raw)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    main()
