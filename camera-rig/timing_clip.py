"""Short Mac webcam timing clips, timestamped at JPEG arrival."""

import subprocess
import tempfile
import threading
from pathlib import Path


class Clip:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = False
        self.path = None
        self.error = ""
        self.count = self.elapsed = self.gap = 0

    def start(self, root):
        with self.lock:
            if self.active:
                return
            root.mkdir(parents=True, exist_ok=True)
            self.path = Path(tempfile.mkdtemp(dir=root, prefix="clip-")) / "video.mp4"
            self.raw = self.path.with_suffix(".mjpeg").open("wb")
            self.csv = self.path.with_name("frames.csv").open("w")
            self.csv.write("frame,arrival_monotonic_ns,interval_ms\n")
            self.count = self.elapsed = self.gap = 0
            self.error = ""
            self.active = True

    def append(self, stamp, jpeg):
        with self.lock:
            if not self.active or self.error:
                return
            if not self.count:
                self.first = self.last = stamp
            delta = (stamp - self.last) / 1e6
            try:
                self.raw.write(jpeg)
                self.csv.write(f"{self.count},{stamp},{delta:.4f}\n")
            except OSError as exc:
                self.error = str(exc)
                return
            self.count += 1
            self.last = stamp
            self.elapsed = (stamp - self.first) / 1e9
            self.gap = max(self.gap, delta)

    def status(self):
        with self.lock:
            return dict(
                active=self.active,
                frames=self.count,
                seconds=self.elapsed,
                fps=(self.count - 1) / self.elapsed if self.elapsed else 0,
                gap=self.gap,
                path=str(self.path or ""),
                error=self.error,
            )

    def stop(self):
        with self.lock:
            if not self.active:
                return
            self.active = False
        try:
            with self.raw, self.csv:
                pass
            if self.error:
                return
            if not self.count:
                self.error = "No frames received"
                return
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-f",
                    "mjpeg",
                    "-framerate",
                    str(self.status()["fps"] or 30),
                    "-i",
                    self.raw.name,
                    "-c:v",
                    "copy",
                    str(self.path.with_suffix(".mov")),
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-loglevel",
                    "error",
                    "-i",
                    str(self.path.with_suffix(".mov")),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.path),
                ],
                check=True,
            )
            self.path.with_suffix(".mjpeg").unlink()
        except (OSError, subprocess.CalledProcessError) as exc:
            self.error = str(exc)
