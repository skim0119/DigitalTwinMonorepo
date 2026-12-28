"""Compare two saved R20 returns using the full-rate digital twin traces."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

from path_rollout import HZ, SUB
from plant import RADII
from render_batch import BG, Renderer, native, profile, surfaces
from render_posture import INK, SLATE, RULE, TEAL, text
from rig_plan import scene


class Case:
    def __init__(self, folder, name, draw):
        meta = json.loads((folder / f"{name}.json").read_text())
        self.label = name
        self.release = (meta["release"]+1)*SUB-1
        g = meta["geom"]
        with np.load(folder / f"{name}.npz") as f:
            self.xyz = f["start"][:, :3]*1000
            self.models = [Renderer(scene(meta["cfg"], g), f[key], draw)
                           for key in ("old", "new")]
        self.ghost = surfaces(np.vstack(([0, 0, 0], self.xyz[:-1])), self.xyz,
                              np.r_[RADII[0], RADII[:-1]]*1000, RADII*1000, [145, 83, 213])
        self.balls = np.vstack([profile(np.array(p), np.array([0, 0, 1]),
                                [(5*np.cos(a), 5*np.sin(a), [78, 87, 99])
                                 for a in np.linspace(-1.57, 1.57, 12)])
                                for p in g["r20_balls_mm"]])
        x, y, _ = g["axis"]
        self.yaw = np.degrees(np.arctan2(y, x))+10
        self.stop = max(len(m.poses) for m in self.models)-1-self.release

    def paint(self, canvas, y, tick, ss):
        # Open the view during the sweep, then look along the cylinder to
        # distinguish the final air gap from continued contact.
        yaw = self.yaw + 38*np.sin(np.pi*min(1, tick/self.stop))**2
        for j, model in enumerate([self.models[0], *self.models]):
            i = min(len(model.poses)-1, self.release+(tick if j else 0))
            mesh = np.vstack((model.geometry(i), self.balls))
            a, b = np.radians([78, yaw])
            basis = np.array([[-np.sin(b), np.cos(b), 0],
                              [np.cos(b)*np.cos(a), np.sin(b)*np.cos(a), -np.sin(a)]])
            center = (np.array([0, 0, -139])-model.center) @ basis.T
            args = (78, yaw, center, 1.19, (462, 390), ss, True)
            solid = model.view(mesh, *args)
            overlay = model.view(np.vstack((mesh, self.ghost)), *args)
            x = 16+j*472
            canvas.paste(Image.blend(solid, overlay, .44), (x,y))
            diff = np.linalg.norm(model.poses[i, :, :3]*1000-self.xyz, axis=1)
            if j:
                text(canvas, (x+231,y+404),
                     f"{np.sqrt(np.mean(diff**2)):.1f} mm RMS    /    {diff[-1]:.1f} mm tip",
                     22, True, TEAL if j==2 else INK, "mm")
                if tick >= self.stop or i == len(model.poses)-1:
                    text(canvas, (x+446,y+24), f"{(i-self.release)/HZ:.2f} s", 18, False, SLATE, "rm")
            else:
                text(canvas, (x+231,y+404), f"R20   /   {self.label}", 21, True, SLATE, "mm")


def main(folder):
    draw = native()
    cases = [Case(folder, name, draw) for name in ("f19a78", "9b8c46")]
    end = max(c.stop for c in cases)

    def frame(tick, ss):
        canvas = Image.new("RGB", (1440, 1024), BG)
        pen = ImageDraw.Draw(canvas)
        text(canvas, (30, 35), "Return to the initial posture", 32, True)
        pen.line((726, 35, 763, 35), fill=(168, 134, 191), width=10)
        text(canvas, (775, 35), "Starting posture", 21, True, (115, 69, 166))
        text(canvas, (1404, 35), "Final state" if tick>=end else f"Release   +{tick/HZ:.1f} s",
             21, True, TEAL, "rm")
        for j, title in enumerate(("Shared hold", "Original release", "CEM release")):
            text(canvas, (247+j*472, 92), title, 24, True, TEAL if j==2 else INK, "mm")
        for k, case in enumerate(cases):
            case.paint(canvas, 121+k*456, tick, ss)
        for y in (66, 114, 557):
            pen.line((25, y, 1415, y), fill=RULE, width=2)
        return canvas

    frame(end, 3).save(folder/"summary.png")
    if "--still" in sys.argv:
        return
    with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-s", "1440x1024", "-r", "24", "-i", "-",
                           "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", str(folder/"release.mp4")],
                          stdin=subprocess.PIPE) as proc:
        for tick in range(0, end, HZ//24):
            proc.stdin.write(frame(tick, 2).tobytes())
        still = frame(end, 2).tobytes()
        for _ in range(36):
            proc.stdin.write(still)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Rendering failed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
