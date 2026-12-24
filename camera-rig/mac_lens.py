"""Local AVFoundation lens calibration with hands-free sampling."""

import argparse
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time
import re

import cv2 as cv
import numpy as np

import calibrate_pi as web
from timing_clip import Clip
from mac_profile import profile, settings, validate_roi
from lens_calibration import detect, fit

DATA = web.ROOT / "data/camera-rig"


class Lens:
    def __init__(self, name, serial):
        if not re.fullmatch("arm_webcam_[a-zA-Z0-9_-]+", name):
            raise ValueError("Use an arm_webcam_* name")
        self.name = name
        self.serial = serial
        (DATA / name).mkdir(exist_ok=True, parents=True)
        self.clip = Clip()
        self.process = None
        self.last = None
        fits = (DATA / name).glob("lens-*/lens.json")
        for path in sorted(fits, key=lambda f: f.stat().st_mtime_ns, reverse=True):
            saved = json.loads(path.read_text())
            if saved.get("serial") == serial and saved.get("name") == name:
                self.restore(path, saved)
                break
        else:
            self.reset()
        self.start()

    def restore(self, path, saved):
        self.reset(path.parent)
        self.pattern = tuple(saved["inner_corners"])
        stamps = saved.get("captured_ns")
        if stamps is None:
            # Legacy sets kept every accepted JPEG, including fit outliers.
            stamps = sorted(
                int(f.stem) for f in self.folder.glob("*.jpg") if f.stem.isdigit()
            )
        for stamp in stamps:
            gray = cv.imread(str(self.folder / f"{stamp}.jpg"), cv.IMREAD_GRAYSCALE)
            if gray is None:
                raise ValueError(f"Missing saved view {stamp}")
            reason, v = detect(gray, self.pattern)
            if reason:
                raise ValueError(f"Cannot reload {stamp}: {reason}")
            self.views.append((*v, stamp))
        self.result = saved["rms_px"]
        self.saved_count = len(self.views)

    def reset(self, folder=None):
        self.folder = folder or Path(
            tempfile.mkdtemp(prefix="lens-", dir=DATA / self.name)
        )
        self.saved_count = 0
        self.extending = False
        self.views = []
        self.pattern = (6, 9)
        self.outline = []
        self.running = False
        self.result = None
        self.error = ""
        self.last_fit = 0
        self.hint = "Show the whole checkerboard"
        self.candidate = None
        self.checked = 0

    def start(self):
        if self.process and self.process.poll() is None:
            return
        devices = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-f",
                "avfoundation",
                "-list_devices",
                "true",
                "-i",
                "",
            ],
            capture_output=True,
            text=True,
        ).stderr.split("AVFoundation audio devices")[0]
        matches = re.findall(
            r"\[(\d+)\] [^\n]*?\[serial:" + re.escape(self.serial) + r"\]", devices
        )
        if len(matches) != 1:
            raise ValueError("Connect the selected USB webcam")
        self.last = None
        p = self.process = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "avfoundation",
                "-framerate",
                "30",
                "-video_size",
                "1280x720",
                "-pixel_format",
                "uyvy422",
                "-i",
                matches[0] + ":none",
                "-fps_mode",
                "passthrough",
                "-c:v",
                "mjpeg",
                "-q:v",
                "2",
                "-f",
                "image2pipe",
                "-",
            ],
            stdout=subprocess.PIPE,
        )

        def pump():
            buf = b""
            while chunk := p.stdout.read1(65536):
                buf += chunk
                while b"\xff\xd9" in buf:
                    jpeg, buf = buf.split(b"\xff\xd9", 1)
                    if p is self.process:
                        self.last = (time.monotonic_ns(), jpeg + b"\xff\xd9")

                        self.clip.append(*self.last)

        threading.Thread(target=pump, daemon=True).start()

    def close(self):
        self.clip.stop()
        self.running = False
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.last = None

    def frame(self):
        if not self.last or time.monotonic_ns() - self.last[0] > 2e9:
            raise ValueError("Waiting for camera")
        return self.last

    def sample(self, stamp, jpeg):
        gray = cv.imdecode(np.frombuffer(jpeg, np.uint8), cv.IMREAD_GRAYSCALE)
        reason, v = detect(gray, self.pattern)
        self.outline = []
        if reason:
            self.candidate = None
            self.hint = {
                "Board missing or incomplete": "Show all corners · check board size",
                "Board too small": "Move closer",
                "Board clipped": "Move away from the edge",
                "Blurred": "Hold still for a moment",
                "Low contrast": "Angle the board away from glare",
            }.get(reason, reason)
            return
        outline = v[1]
        self.outline = outline.tolist()
        # Scale the duplicate-view radius down for small projected boards.
        separation = min(38, 0.15 * np.sqrt(cv.contourArea(outline)))
        if any(
            min(
                np.linalg.norm(outline - np.roll(o, i, axis=0), axis=1).mean()
                for i in (0, 2)
            )
            < separation
            for _, o, _, _ in self.views
        ):
            self.hint = "Move to a new area or tilt the board"
            self.candidate = None
            return
        last = self.candidate
        self.candidate = outline
        self.hint = "Board detected · hold still"
        if (
            not self.running
            or last is None
            or np.linalg.norm(outline - last, axis=1).mean() > 12
        ):
            return
        (self.folder / f"{stamp}.jpg").write_bytes(jpeg)
        self.views.append((*v, stamp))
        self.candidate = None
        self.hint = "View saved · move the board"
        if (
            not self.extending
            and len(self.views) >= 18
            and len(self.views) >= self.last_fit + 3
        ):
            self.solve()

    def solve(self):
        self.last_fit = len(self.views)
        try:
            result = fit(list(self.views), self.pattern, (1280, 720))
        except (ValueError, cv.error) as exc:
            self.error = str(exc)
            return
        result["frame_monotonic_ns"] = result.pop("frame_indices")
        result["captured_ns"] = [v[3] for v in self.views]
        result.update(name=self.name, serial=self.serial, kind="intrinsics")
        target = DATA / "intrinsics" / (self.name + ".json")
        target.parent.mkdir(exist_ok=True)
        raw = json.dumps(result, indent=2, allow_nan=False)
        current = self.folder / "lens.json"
        if current.exists():
            (self.folder / f"previous-{time.time_ns()}.json").write_bytes(
                current.read_bytes()
            )
        temp = current.with_suffix(".tmp")
        temp.write_text(raw)
        temp.replace(current)
        self.saved_count = len(self.views)
        self.extending = False
        tmp = target.with_suffix(".tmp")
        tmp.write_text(raw)
        tmp.replace(target)
        self.running = False
        self.error = ""
        self.result = result["rms_px"]

    def action(self, d):
        cmd = d["action"]
        if cmd == "region":
            validate_roi(d["roi"])
            dest = DATA / "regions" / (self.name + ".json")
            dest.parent.mkdir(exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(d["roi"]))
            tmp.replace(dest)
        if cmd == "snapshot":
            import base64

            stamp, jpeg = self.frame()
            return dict(stamp=stamp, image=base64.b64encode(jpeg).decode())
        if cmd == "record":
            self.frame()
            self.clip.start(DATA / self.name / "timing")
        elif cmd == "finish":
            self.clip.stop()
        elif cmd == "stop":
            self.close()
        elif cmd == "open":
            self.start()
        elif cmd == "reset":
            self.reset()
        elif cmd == "add" and self.result is not None:
            self.start()
            self.extending = True
            self.running = True
            self.candidate = None
            self.error = ""
        elif cmd == "undo" and len(self.views) > self.saved_count:
            self.views.pop()
            self.candidate = None
            self.error = ""
        elif cmd == "pause":
            self.running = False
        elif cmd == "run" and (self.result is None or self.extending):
            self.running = True
        elif (
            cmd == "fit"
            and len(self.views) >= 12
            and len(self.views) > self.saved_count
        ):
            self.solve()
        elif cmd == "pattern" and not self.views:
            self.pattern = (5, 8) if d["width"] == 5 else (6, 9)
            self.candidate = None
        elif cmd == "status" and self.last and (self.result is None or self.extending):
            stamp, jpeg = self.frame()
            if stamp - self.checked >= 200_000_000:
                self.checked = stamp
                self.sample(stamp, jpeg)
        try:
            ready = profile(DATA, self.name)["serial"] == self.serial
        except (FileNotFoundError, ValueError):
            ready = False
        return dict(
            registered=ready,
            roi=settings(DATA, self.name),
            name=self.name,
            clip=self.clip.status(),
            live=self.process.poll() is None,
            running=self.running,
            pattern=self.pattern[0],
            points=[v[1].mean(0).tolist() for v in self.views],
            outline=self.outline,
            hint=self.hint,
            error=self.error,
            saved_count=self.saved_count,
            extending=self.extending,
            rms=self.result,
        )


class Page(web.Handler):
    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{web.PORT}" or self.path != "/":
            return self.send_error(403)
        self.send(
            Path(__file__)
            .with_suffix(".html")
            .read_bytes()
            .replace(
                b"CALIBRATION_CSS",
                Path(__file__).with_name("calibration.css").read_bytes(),
            )
            .replace(b"SESSION_KEY", web.TOKEN.encode()),
            "text/html; charset=utf-8",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("serial")
    args = p.parse_args()
    web.PORT = 8770
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    with web.ThreadingHTTPServer(("127.0.0.1", web.PORT), Page) as server:
        web.station = Lens(args.name, args.serial)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            web.station.close()
