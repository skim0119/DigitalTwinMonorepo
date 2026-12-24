"""Multi-camera V4L2 recorder. No GPIO, motor or OpenCV dependency."""

import csv
import json
from pathlib import Path
import re
import signal
import subprocess
import threading
import time

import numpy as np


def validate_roi(rect):
    """Half-open rectangle in native image pixels. None selects the whole frame."""
    if rect is None:
        return
    if (
        type(rect) is not list
        or len(rect) != 4
        or any(type(v) is not int for v in rect)
    ):
        raise ValueError("ROI needs four integer pixels [left, top, width, height]")
    x, y, w, h = rect
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > 1280 or y + h > 720:
        raise ValueError("ROI must fit inside the 1280 × 720 frame")


def check(cameras, calibrated=True):
    for key in ("device", "name"):
        if len({c[key] for c in cameras}) != len(cameras):
            raise ValueError(f"Duplicate camera {key}")
    for cam in cameras:
        validate_roi(cam.get("roi_px"))
        if not re.fullmatch(r"arm_webcam_[A-Za-z0-9_-]+", cam["name"]):
            raise ValueError("Use an arm_webcam_* rigid body")
        if not re.fullmatch(
            r"/dev/(video\d+|v4l/by-(id|path)/[A-Za-z0-9:_.+-]+)", cam["device"]
        ):
            raise ValueError("Expected a V4L2 device path")
        if type(cam["fps"]) is not int or not 1 <= cam["fps"] <= 60:
            raise ValueError("Specify integer camera fps from 1 to 60")
        if calibrated:
            cal = cam["calibration"]
            if (
                cal["name"] != cam["name"]
                or cal["device"] != cam["device"]
                or cal["image_size"] != [1280, 720]
            ):
                raise ValueError(
                    "Calibration belongs to a different camera or capture mode"
                )
            for key, shape in (
                ("camera_matrix", (3, 3)),
                ("distortion", (5,)),
                ("body_to_optical_mm", (4, 4)),
            ):
                a = np.asarray(cal[key], float)
                if a.shape != shape or not np.isfinite(a).all():
                    raise ValueError(f"Invalid camera {key}")
            transform = np.array(cal["body_to_optical_mm"])
            R = transform[:3, :3]
            if (
                not np.allclose(R.T @ R, np.eye(3), atol=1e-5)
                or np.linalg.det(R) < 0
                or not np.allclose(transform[3], [0, 0, 0, 1])
                or not 0 <= cal["registration_rms_px"] <= 3
                or not 0 <= cal["rms_px"] <= 3
                or min(cal["camera_matrix"][i][i] for i in range(2)) <= 0
            ):
                raise ValueError("Check camera calibration and reprojection errors")


def timestamp(pts, num, den, mono, wall):
    """Map a kernel V4L2 timestamp, rejecting zero-based or stale clocks."""
    stamp = (pts * num * 1_000_000_000 + den // 2) // den
    if abs(stamp - wall) < abs(stamp - mono):
        kind = "realtime"
        stamp += mono - wall
    else:
        kind = "monotonic"
    if not -20_000_000 <= mono - stamp < 1_000_000_000:
        raise ValueError("Video timestamps do not match the Pi clock")
    return kind, stamp


class Camera:
    def __init__(self, cam, folder):
        self.cam = cam
        self.folder = folder / cam["name"]
        self.folder.mkdir()
        (self.folder / "camera.json").write_text(json.dumps(cam, indent=2))
        self.count = self.size = self.gaps = 0
        self.issue = None
        self.latest = None
        self.last = 0
        self.recent = []
        self.proc = None
        self.thread = threading.Thread(target=self.log, name=cam["name"])

    def start(self):
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-n",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-copyts",
            "-f",
            "v4l2",
            "-input_format",
            "mjpeg",
            "-video_size",
            "1280x720",
            "-framerate",
            str(self.cam["fps"]),
            "-i",
            self.cam["device"],
        ]
        self.launch(cmd)

    def launch(self, cmd):
        maps = ["-map", "0:v:0", "-c:v", "copy", "-copytb", "1"]
        with (self.folder / "ffmpeg.log").open("wb") as err:
            self.proc = subprocess.Popen(
                [
                    *cmd,
                    *maps,
                    "-flush_packets",
                    "1",
                    "-f",
                    "framecrc",
                    "pipe:1",
                    *maps,
                    "-flush_packets",
                    "1",
                    "-f",
                    "mjpeg",
                    str(self.folder / "video.mjpg"),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=err,
                start_new_session=True,
            )
        self.thread.start()

    def log(self):
        try:
            with (
                self.proc.stdout as pipe,
                (self.folder / "frames.csv").open("w", newline="") as out,
            ):
                csvout = csv.writer(out)
                csvout.writerow(
                    [
                        "index",
                        "monotonic_ns",
                        "arrival_ns",
                        "clock",
                        "pts",
                        "tb_num",
                        "tb_den",
                        "offset",
                        "bytes",
                        "crc",
                    ]
                )
                for raw in pipe:
                    line = raw.decode().strip()
                    if (
                        line.startswith("#dimensions 0:")
                        and line.split(":")[1].strip() != "1280x720"
                    ):
                        raise ValueError(
                            "Camera did not accept the calibrated 1280x720 resolution"
                        )
                    if line.startswith("#tb 0:"):
                        num, den = map(int, line.split(":")[1].split("/"))
                    if not line or line.startswith("#"):
                        continue
                    mono = time.monotonic_ns()
                    parts = [s.strip() for s in line.split(",")]
                    pts, size = int(parts[2]), int(parts[4])
                    clock, stamp = timestamp(pts, num, den, mono, time.time_ns())
                    if stamp <= self.last:
                        raise ValueError("Non-increasing video timestamps")
                    if self.last and stamp - self.last > 1.6e9 / self.cam["fps"]:
                        self.gaps += 1
                    csvout.writerow(
                        [
                            self.count,
                            stamp,
                            mono,
                            clock,
                            pts,
                            num,
                            den,
                            self.size,
                            size,
                            parts[5],
                        ]
                    )
                    out.flush()
                    self.latest = (stamp, self.size, size)
                    self.size += size
                    self.recent = [*self.recent[-2:], stamp]
                    self.count += 1
                    self.last = stamp
        except Exception as err:
            self.issue = str(err)

    def ready(self):
        if self.issue or self.proc.poll() is not None:
            raise RuntimeError(
                f"{self.cam['name']} {self.issue or 'capture exited, check ffmpeg.log'}"
            )
        return self.count >= 3 and time.monotonic_ns() - self.last < max(
            0.5e9, 2e9 / self.cam["fps"]
        )

    def stop(self):
        if self.proc:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGINT)
            else:
                self.issue = self.issue or "Recorder ended early"
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                self.issue = "Recorder timeout"
            self.thread.join()
            if self.proc.returncode not in (0, 255):
                self.issue = self.issue or f"ffmpeg exited {self.proc.returncode}"
        path = self.folder / "video.mjpg"
        if not self.count or not path.exists() or self.size != path.stat().st_size:
            self.issue = self.issue or "Video size differs from timestamp index"
        return dict(
            name=self.cam["name"],
            frames=self.count,
            interval_gaps=self.gaps,
            issue=self.issue,
        )


class Recorder:
    """Call start once, then always call stop, even after partial startup."""

    def __init__(self, cameras, folder, *, calibrated=True):
        check(cameras, calibrated)
        self.streams = [Camera(c, Path(folder)) for c in cameras]

    def start(self):
        devices = [Path(s.cam["device"]).resolve(strict=True) for s in self.streams]
        if len(set(devices)) != len(devices):
            raise ValueError("Multiple camera names resolve to one device")
        for s in self.streams:
            s.start()
        deadline = time.monotonic() + 8
        while not self.ready():
            if time.monotonic() > deadline:
                raise RuntimeError(
                    "Camera frame timeout. Check supported formats and USB bandwidth."
                )
            time.sleep(0.05)

    def ready(self):
        return all(s.ready() for s in self.streams)

    def verify_timing(self, frames):
        """Check synchronization with tracked poses while the rig is still idle."""
        report = {}
        for stream in self.streams:
            name = stream.cam["name"]
            stamps = [f["monotonic_ns"] for f in frames if name in f["bodies"]]
            times = stream.recent
            if len(times) < 3 or not stamps:
                raise RuntimeError(f"{name} needs tracked, timestamped video")
            errors = [min(stamps, key=lambda t: abs(t - v)) - v for v in times]
            if max(map(abs, errors)) > 30_000_000:
                raise RuntimeError(
                    f"{name} frame and mocap timestamps differ by over 30 ms"
                )
            report[name] = [dt / 1e6 for dt in errors]
        return report

    def stop(self):
        return [s.stop() for s in self.streams]
