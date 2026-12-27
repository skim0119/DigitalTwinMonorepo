"""Render the recorded 3D geometry of a simulated batch. No camera input."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from plant import LENGTHS, RADII
from target import read_target
from visualization.links import tapered_link_mesh

# Color specifies surface finish only. No estimated or measured force overlays.
BODY = [53, 110, 174]
CABLE = [40, 52, 72]
MOUNT = [74, 90, 114]
METAL = [167, 182, 197]
OBJECT = [244, 154, 46]
BG = (248, 249, 251)


def native():
    with TemporaryDirectory() as folder:
        path = Path(folder) / "studio.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("studio.cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    lib.studio.argtypes = [
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_float,
        ct.c_void_p,
        ct.c_int,
    ]
    lib.studio.restype = None
    return lib.studio


def surfaces(a, b, r, s, color):
    count = len(a)
    return np.column_stack(
        (
            a,
            b,
            np.broadcast_to(r, (count,)),
            np.broadcast_to(s, (count,)),
            np.broadcast_to(color, (count, 3)),
        )
    )


def profile(center, axis, rings):
    r, z = np.asarray([pair[:2] for pair in rings]).T
    coords = center + z[:, None] * axis
    return surfaces(
        coords[:-1], coords[1:], r[:-1], r[1:], [pair[2] for pair in rings[1:]]
    )


class Renderer:
    def __init__(self, target, poses, draw):
        self.target = target
        self.poses = poses
        self.center = self.target.position * 1000
        self.axes = self.target.rotation.as_matrix().T
        self.draw = draw
        cylinder = self.target
        r, h = cylinder.radius_mm, cylinder.height_mm / 2
        self.fixed = np.vstack(
            [
                profile(
                    self.center,
                    self.axes[2],
                    [
                        (0, -h),
                        (r - 0.2, -h + 0.001, OBJECT),
                        (r, -h + 0.2, OBJECT),
                        (r, h - 0.2, OBJECT),
                        (r - 0.2, h - 0.001, OBJECT),
                        (0, h, OBJECT),
                    ],
                ),
                profile(
                    np.zeros(3),
                    np.array([0, 0, 1]),
                    [
                        (0, 0),
                        (21, 0.001, MOUNT),
                        (21, 3, MOUNT),
                        (25, 3.01, METAL),
                        (25, 8, METAL),
                        (24, 9, METAL),
                        (0, 9.01, MOUNT),
                    ],
                ),
            ]
        )
        # Read each radial section from the same revolved link mesh as the twin.
        sections = []
        for r, length in zip(RADII, LENGTHS):
            mesh = tapered_link_mesh(r, length / 2, sides=8)
            sections.append(
                np.asarray(mesh.vertices).reshape(-1, 3)[::8, [0, 2]] * 1000
            )
        self.r, self.z = np.stack(sections).transpose(2, 0, 1)
        theta = np.arange(6) * np.pi / 3
        self.guides = np.column_stack((np.cos(theta), np.sin(theta), np.zeros(6)))

    def geometry(self, k):
        p = self.poses[k]
        ends = p[:, :3] * 1000
        centers = (ends + np.vstack(([0, 0, 0], ends[:-1]))) / 2
        rot = Rotation.from_quat(p[:, 3:]).as_matrix()
        axial = rot[:, :, 2]
        ring = centers[:, None, :] + self.z[:, :, None] * axial[:, None, :]
        following = np.roll(ring, -1, axis=1)
        # A small offset locates the annular faces perpendicular to the axis.
        flat = np.roll(self.z, -1, axis=1) == self.z
        following += 0.001 * flat[:, :, None] * axial[:, None, :]
        bodies = surfaces(
            ring.reshape(-1, 3),
            following.reshape(-1, 3),
            self.r.ravel(),
            np.roll(self.r, -1, axis=1).ravel(),
            BODY,
        )
        guides = centers[:, None, :] + 800 * RADII[:, None, None] * (
            self.guides @ rot.transpose(0, 2, 1)
        )
        offset = 230 * LENGTHS[:, None, None] * axial[:, None, :]
        cords = surfaces(
            (guides - offset)[:-1].reshape(-1, 3),
            (guides + offset)[1:].reshape(-1, 3),
            0.5,
            0.5,
            CABLE,
        )
        return np.vstack((self.fixed, bodies, cords))

    def view(self, geometry, tilt, azimuth, center, scale, size, ss=2, world=False):
        a, b = np.radians([tilt, azimuth])
        x, y, z = np.eye(3) if world else self.axes
        side = y * np.cos(b) - x * np.sin(b)
        f = x * np.cos(b) + y * np.sin(b)
        matrix = np.array(
            [side, f * np.cos(a) - z * np.sin(a), z * np.cos(a) + f * np.sin(a)]
        ).T
        mesh = geometry.astype("f")
        mesh[:, :6] = (
            (geometry[:, :6].reshape(-1, 3) - self.center) @ matrix - [*center, 0]
        ).reshape(-1, 6)
        w, h = size
        pixels = np.empty((ss * h, ss * w, 3), dtype=np.uint8)
        pixels[:] = BG if world else (237, 242, 248)
        self.draw(
            pixels.ctypes.data, ss * w, ss * h, scale * ss, mesh.ctypes.data, len(mesh)
        )
        im = Image.fromarray(pixels)
        return im.resize(size, Image.Resampling.LANCZOS) if ss > 1 else im


class Scene(Renderer):
    def __init__(self, folder, orbit=False):
        self.orbit = orbit
        self.meta = json.loads((folder / "batch.json").read_text())
        with np.load(folder / "execution.npz") as sim:
            super().__init__(read_target(folder / "scene.json"), sim["poses"], native())
        self.hz = self.meta["simulation_hz"]
        self.frames = self.meta["command_hz"]

    def frame(self, k, factor=1):
        geom = self.geometry(k)
        t = (k + 1) / self.hz
        zoom = wide = 0.0

        def ease(u):
            u = max(0.0, min(1.0, u))
            return u * u * (3 - 2 * u)

        for r in self.meta["trials"]:
            delta = t - r["start"] / self.frames
            if self.orbit:
                zoom = max(
                    zoom, ease((delta - 1.67) / 1.08) * ease((4.67 - delta) / 1.3)
                )
                wide = max(
                    wide,
                    ease((delta - 3.38) / 1.2)
                    * ease((r["stop"] / self.frames - t) / 1.45),
                )
                continue
            zoom = max(zoom, ease((delta - 1.87) / 0.68) * ease((4.06 - delta) / 0.72))
            wide = max(
                wide,
                ease((delta - 3.38) / 0.65)
                * ease((r["stop"] / self.frames - t) / 1.25),
            )
        if self.orbit:
            return self.view(
                geom,
                70 - 32 * zoom,
                120 + 22 * np.cos((t - 3.5) * np.pi / 7.85),
                (37 + 50 * wide - 9 * zoom, 14 - 42 * zoom),
                (3.18 + 1.52 * zoom) * factor,
                (1920 * factor, 1080 * factor),
                world=True,
            )
        im = Image.new("RGB", (1920 * factor, 1080 * factor), BG)
        im.paste(
            self.view(
                geom,
                68,
                110,
                (81, 9),
                2.9 * factor,
                (1080 * factor, 1080 * factor),
                world=True,
            ),
            (0, 0),
        )
        scale = 3.15 + 6.35 * zoom - 0.45 * wide
        im.paste(
            self.view(
                geom,
                0,
                0,
                (0, -42 + 41 * zoom - 38 * wide),
                scale * factor,
                (840 * factor, 1080 * factor),
            ),
            (1080 * factor, 0),
        )
        return im


def render(scene, output, workers, fps=60):
    if scene.hz % fps:
        raise ValueError("Video rate must divide the simulation rate")
    stride = scene.hz // fps
    frames = range(stride - 1, len(scene.poses), stride)
    args = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with (
        subprocess.Popen(args, stdin=subprocess.PIPE) as ff,
        ThreadPoolExecutor(workers) as pool,
    ):
        for j in range(0, len(frames), workers * 3):
            for im in pool.map(scene.frame, frames[j : j + workers * 3]):
                ff.stdin.write(im.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--orbit", action="store_true", help="Use one moving viewpoint")
    p.add_argument(
        "--stills", action="store_true", help="Save a 4K PNG at each mid-hold"
    )
    args = p.parse_args()
    name = "orbit" if args.orbit else "grasp"
    scene = Scene(args.session, args.orbit)
    if args.stills:
        for i, trial in enumerate(scene.meta["trials"], 1):
            t = (trial["hold"] + trial["release"]) / (2 * scene.frames)
            frame = scene.frame(round(t * scene.hz) - 1, factor=2)
            frame.save(args.session / f"{name}-hold-{i}.png")
    else:
        render(scene, args.session / f"{name}.mp4", args.workers)
