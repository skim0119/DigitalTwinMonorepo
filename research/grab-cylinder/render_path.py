"""Synchronized R16 motion comparison. Read only measured Newton frames."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from path_rollout import HZ
from posture import CASES
from render_batch import BG, Renderer, native, render
from render_posture import INK, SLATE, RULE, TEAL, text
from rig_plan import scene


class Panel:
    def __init__(self, path, sign, draw):
        self.sign = sign
        self.name = "Clockwise" if sign == -1 else "Counterclockwise"
        with np.load(path / f"motion-{sign:+}.npz") as f:
            self.pose = np.concatenate((f["start_pose"][None], f["poses"]))
            self.arc = np.r_[0, sign*f["turn"]]
            self.links = np.r_[0, f["links"]]
            self.hold = f["ends"][-2]
            self.state = [f[f"field{i}"] for i in range(5)]
        self.stop = len(self.pose)-1
        result = json.loads((path / f"result-{sign:+}.json").read_text())
        self.time = result["wall_s"]
        self.replay = result["log"][-1]["wall_s"]
        self.report = result["report"]
        self.accepted = result["held"]
        center, axis, radius = CASES["horizontal"]
        self.model = Renderer(scene(dict(cylinder=f"arm_cyl_{radius}mm", length_mm=180),
                                    dict(center_mm=center, axis=np.asarray(axis, float))), self.pose, draw)
        # Fit the entire path first. Ease into a closer view during the hold.
        self.tilt, self.yaw = 70, -32
        a, b = np.radians([self.tilt, self.yaw])
        basis = np.array([[-np.sin(b), np.cos(b), 0],
                          [np.cos(b)*np.cos(a), np.sin(b)*np.cos(a), -np.sin(a)]])
        xy = self.pose[:, :, :3].reshape(-1,3)*1000
        xyz = np.vstack((xy, [0, 0, 8], [100,66,-105], [-80,66,-105]))
        points = (xyz-self.model.center) @ basis.T
        self.center = (points.max(0)+points.min(0))/2
        self.scale = min([574, 672]/(np.ptp(points, axis=0)+58))
        late = self.pose[self.hold:, :, :3].reshape(-1,3)*1000
        close = (np.vstack([late, xyz[-3:]])-self.model.center) @ basis.T
        self.close = (close.max(0)+close.min(0))/2
        self.zoom = min([568, 664]/(np.ptp(close, axis=0)+60))

    def paint(self, image, off, tick, ss):
        i = min(self.stop, tick)
        geom = self.model.geometry(i)
        u = np.clip((i-self.hold)/(2*HZ), 0, 1)
        u = u*u*(3-2*u)
        center = self.center + u*(self.close-self.center)
        scale = self.scale + u*(self.zoom-self.scale)
        view = self.model.view(geom, self.tilt, self.yaw, center, scale,
                               (592, 694), ss, True)
        image.paste(view, (off+3, 168))
        # Looking along the cylinder from its positive X end.
        end = self.model.view(geom, 90, 0, (0, 0), 2.48, (326, 326), ss, True)
        image.paste(end, (off+606, 344))
        d = ImageDraw.Draw(image)
        d.rectangle((off+606, 344, off+932, 670), outline=RULE, width=2)
        text(image, (off+769, 703), "From the free end", 24, color=SLATE, anchor="mm")
        text(image, (off+40, 135), self.name, 38, True)
        phase = "Complete" if tick >= self.stop else "Hold" if i >= self.hold else "Approach"
        text(image, (off+920, 135), f"{phase}     {i/HZ:.1f} s", 30, True, TEAL, "rm")
        text(image, (off+40, 900), "Loaded arc", 27, True)
        arc = 0 if abs(self.arc[i]) < .5 else self.arc[i]
        noun = "link" if self.links[i] == 1 else "links"
        text(image, (off+916, 900), f"{arc:.0f}°   /   {self.links[i]} loaded {noun}",
             28, True, TEAL if self.arc[i]>180 else SLATE, "rm")
        left, right, y = off+40, off+920, 1020
        def x(k):
            return left+(right-left)*k/self.stop

        d.rectangle((x(self.hold), y-94, right, y), fill="#e2f1ec")
        d.line((left, y, right, y), fill=RULE, width=2)
        d.line((left, y-54, right, y-54), fill="#a9b7bf", width=2)
        text(image, (left, y-72), "180°", 19, color=SLATE)
        if i:
            samples = np.unique(np.r_[np.arange(0,i,4), i])
            d.line([(x(j), y-.3*np.clip(self.arc[j], -30, 310)) for j in samples], fill=TEAL, width=4)
        d.line((x(i), y-96, x(i), y+5), fill=INK, width=2)
        text(image, (left, 1046), "0 s", 20, color=SLATE)
        text(image, (x(self.hold), 1046), "Hold", 20, color=SLATE, anchor="mm")
        text(image, (right, 1046), f"{self.stop/HZ:.1f} s", 20, color=SLATE, anchor="rm")


class Pair:
    hz = HZ

    def __init__(self, folder):
        self.panels = [Panel(folder, sign, native()) for sign in (-1, 1)]
        a, b = self.panels
        for x, y in zip(a.state, b.state, strict=True):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(a.pose[0], b.pose[0])
        self.poses = range(max(a.stop, b.stop)+HZ)

    def frame(self, k, factor=1):
        im = Image.new("RGB", (1920,1080), BG)
        d = ImageDraw.Draw(im)
        d.rectangle((0,0,1920,82), fill=INK)
        text(im,(40,42),"Horizontal cylinder    /    Ø32 × 180 mm", 33, True, "white")
        text(im,(1880,42),"Newton / Warp     ·     VFP     ·     240 Hz", 27, color="white", anchor="rm")
        d.line((960,105,960,1050), fill=RULE, width=2)
        for j, panel in enumerate(self.panels):
            panel.paint(im, j*960, k, factor)
        return im

    def summary(self, folder):
        image = Image.new("RGB", (2160, 1120), BG)
        text(image, (36, 48), "Two approaches from the same hanging rest", 44, True)
        text(image, (2124, 48), "Horizontal R16    /    Newton VFP    /    240 Hz", 26,
             color=SLATE, anchor="rm")
        times = [0, 3, 7, 10, 13, 16, 19, None]
        with (folder / "summary.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["winding", "hold_start_s", "end_s", "last_continuous_wrap_s",
                             "min_degrees_final_second", "min_links_final_second",
                             "drift_mm_final_second", "peak_penetration_mm", "path_pass",
                             "target_rms_mm", "pass_wall_s", "replay_wall_s"])
            for row, panel in enumerate(self.panels):
                top = 100+508*row
                d = ImageDraw.Draw(image)
                d.rectangle((0,top,2160,top+64),fill="#e2ecf2")
                text(image,(36,top+32), panel.name, 32, True)
                r = panel.report
                good = (panel.arc > 180) & (panel.links >= 3)
                seconds = (panel.stop-np.flatnonzero(~good)[-1])/HZ
                writer.writerow([panel.name, panel.hold/HZ, panel.stop/HZ, seconds,
                                 r["turn"], r["links"], r["drift_mm"], r["overlap_mm"],
                                 panel.accepted, r["rms_mm"], panel.time, panel.replay])
                text(image,(2124,top+32),f'{seconds:.2f} s continuously wrapped at the end',
                     26, color=SLATE, anchor="rm")
                for j, sec in enumerate(times):
                    i = min(panel.stop, sec*HZ) if sec is not None else panel.stop
                    geom = panel.model.geometry(i)
                    view = panel.model.view(geom, 90, 0, (16,25), 1.03, (268,342), 3, True)
                    image.paste(view, (270*j,top+68))
                    text(image, (135+270*j,top+437),f"{i/HZ:.1f} s",26,True,anchor="mm")
                    turn = max(0, panel.arc[i])
                    text(image,(135+270*j,top+475),f"{turn:.0f}° loaded",23,
                         color=TEAL if good[i] else SLATE,anchor="mm")
        image.save(folder/"sequence.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    pair = Pair(args.folder)
    pair.summary(args.folder)
    pair.frame(max(p.stop for p in pair.panels), 2).save(args.folder/"final.png")
    if args.video:
        render(pair, args.folder/"approach.mp4", 4, fps=30)
