"""Headless calibration on spirob. Access the loopback server over SSH."""

from collections import deque
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import signal
import threading
import time
from uuid import uuid4
import sys

import numpy as np
import cv2 as cv
from register import ROOT, solve
from camera_rig import Recorder, check
from profiles import optics, publish, load_lens, lens_path, saved_region, save_region
from lens_calibration import detect, fit
from rig import pose

sys.path.insert(0, str(ROOT / "stream-mocap"))
from stream_mocap import Reader  # noqa: E402


def middle(points):
    """CW-500 configuration A. Require one unambiguous 500 mm triplet."""
    p = np.asarray(points, float)
    found = []
    for i, a in enumerate(p):
        for j in (
            np.flatnonzero(abs(np.linalg.norm(p[i + 1 :] - a, axis=1) - 500) < 5)
            + i
            + 1
        ):
            u = (p[j] - a) / np.linalg.norm(p[j] - a)
            along = (p - a) @ u
            dist = np.linalg.norm(p - a - along[:, None] * u, axis=1)
            found.extend(p[(along > 10) & (along < 490) & (dist < 4)])
    if len(found) != 1:
        raise ValueError(
            "Show all three CW-500 markers to mocap. Check configuration A and remove reflections."
        )
    return found[0]


class Tracking:
    def __init__(self, name, log):
        self.log = log
        self.name = name
        self.poses = deque(maxlen=400)
        self.clouds = deque(maxlen=400)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        def stamp(f):
            t = f.header.stamp
            return t.sec * 10**9 + t.nanosec + time.monotonic_ns() - time.time_ns()

        def cloud(f):
            self.clouds.append(
                (stamp(f), np.frombuffer(f.data, "<f4").reshape(-1, 3) * 1000)
            )

        def bodies(f):
            for b in f.poses:
                if b.name == self.name:
                    p, q = b.pose.position, b.pose.orientation
                    self.poses.append((stamp(f), [p.x, p.y, p.z, q.x, q.y, q.z, q.w]))

        with Reader(poses=bodies, cloud=cloud, latest=False) as r:
            while not self.done.is_set():
                r.poll(0.04)

    def point(self, when, *, immediate=False):
        def closest(source, t):
            rows = list(source)
            if not rows:
                raise ValueError("Need the webcam rigid body and NatNet marker cloud")
            k, item = min(rows, key=lambda pair: abs(pair[0] - t))
            if abs(k - t) > 30_000_000:
                raise ValueError("Missing synchronized mocap. Capture again.")
            return item

        xyz = []
        times = (when,) if immediate else (when - 180_000_000, when - 90_000_000, when)
        for t in times:
            p, R = pose(closest(self.poses, t))
            cloud = closest(self.clouds, t)
            print(
                json.dumps(
                    dict(
                        monotonic_ns=t,
                        pose=closest(self.poses, t),
                        cloud_mm=cloud.tolist(),
                    )
                ),
                file=self.log,
                flush=True,
            )
            xyz.append(R.T @ (middle(cloud) - p))
        if not immediate and np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1)) > 3:
            raise ValueError("Hold the wand still for half a second")
        return xyz[-1].tolist()


def devices():
    return sorted(
        str(p)
        for pat in ("v4l/by-id/*", "v4l/by-path/*", "video[0-9]*")
        for p in Path("/dev").glob(pat)
    )


class Station:
    recorder = tracking = cam = None

    def close(self):
        if self.tracking:
            self.tracking.done.set()
            self.tracking.thread.join()
            self.tracking = None
        if self.recorder:
            report = self.recorder.stop()
            self.recorder = None
            self.save("capture", report)
            if self.tracking_log:
                self.tracking_log.close()
            print(
                f"Closed. Archive from workstation with python3 scripts/archive_staging.py {self.folder.name}",
                flush=True,
            )
        self.cam = None

    def save(self, key, obj):
        (self.folder / (key + ".json")).write_text(
            json.dumps(obj, indent=2, allow_nan=False)
        )

    def frame(self):
        if not self.recorder or not self.recorder.ready():
            raise ValueError("Open a camera with fresh frames")
        stream = self.recorder.streams[0]
        stamp, start, n = stream.latest
        with (stream.folder / "video.mjpg").open("rb") as f:
            f.seek(start)
            frame = f.read(n)
        if len(frame) != n:
            raise ValueError("Frame still arriving. Retry.")
        return stamp, frame

    def action(self, d):
        cmd = d["action"]
        if cmd == "devices":
            return dict(devices=devices())
        if cmd == "close":
            self.close()
            return dict(message="Camera released")
        if cmd == "open":
            if self.recorder:
                raise ValueError("Close the current camera first")
            cam = dict(name=d["name"], device=d["device"], fps=int(d["fps"]))
            check([cam], False)
            if cam["device"] not in devices():
                raise ValueError("Select a connected webcam")
            region = saved_region(cam)
            self.folder = ROOT / "data/staging" / ("webcam-" + str(uuid4()))
            self.folder.mkdir(parents=True)
            self.cam = cam
            self.views, self.samples = [], []
            self.lens = self.pending = self.solution = None
            self.pattern = (6, 9) if d["pattern"] == "6" else (5, 8)
            self.lock = False
            self.tracking_log = None
            self.recorder = Recorder([cam], self.folder, calibrated=False)
            try:
                self.recorder.start()
                self.tracking_log = (self.folder / "tracking.jsonl").open("w")
                self.tracking = Tracking(cam["name"], self.tracking_log)
            except Exception:
                self.close()
                raise
            self.settings = optics(cam["device"])
            return dict(
                savedLens=lens_path(cam).is_file(),
                roi_px=region,
                message="Live · "
                + str(
                    self.settings
                    or "Lens controls unavailable. Calibration can continue."
                ),
            )
        if not self.cam:
            raise ValueError("Open a camera first")
        if cmd == "roi":
            rect = d["roi_px"]
            save_region(self.cam, rect)
            self.save("region", dict(roi_px=rect, image_size=[1280, 720]))
            return dict(
                roi_px=rect,
                message="Region saved for future recordings"
                if rect
                else "Full frame selected",
            )
        if cmd in ("import", "reuse"):
            if self.views or self.lens:
                raise ValueError("Reopen the camera to switch lens fits")
            self.lens = load_lens(self.cam, d["lens"] if cmd == "import" else None)
            self.save("lens", self.lens)
            return dict(
                message=f"Lens loaded · RMS {self.lens['rms_px']:.3f} px · continue with the CW-500"
            )
        if cmd == "lock":
            if self.views or self.lens:
                raise ValueError("Reopen the camera to change focus after sampling")
            self.settings = optics(self.cam["device"], True)
            self.lock = any(
                self.settings.get(k) == 0
                for k in ("focus_auto", "focus_automatic_continuous")
            )
            return dict(
                message=(
                    "Autofocus off"
                    if self.lock
                    else "Focus lock unavailable or unconfirmed"
                )
                + " · "
                + str(self.settings)
            )
        if cmd == "board":
            if self.lens:
                raise ValueError("Lens fitted. Continue with the wand.")
            stamp, frame = self.frame()
            reason, v = detect(
                cv.imdecode(np.frombuffer(frame, np.uint8), cv.IMREAD_GRAYSCALE),
                self.pattern,
            )
            if reason:
                raise ValueError(reason)
            if any(
                np.linalg.norm(v[1] - o, axis=1).mean() < 30
                for _, o, _, _ in self.views
            ):
                raise ValueError("Move or tilt the checkerboard farther")
            self.views.append((*v, stamp))
            return dict(
                message=f"{len(self.views)} checkerboard views saved · minimum 12"
            )
        if cmd == "lens":
            if self.lens or len(self.views) < 12:
                raise ValueError("Need 12 distinct views before fitting once")
            self.lens = fit(list(self.views), self.pattern, (1280, 720))
            self.lens["frame_monotonic_ns"] = self.lens.pop("frame_indices")
            self.save("lens", self.lens)
            return dict(
                message=f"Lens RMS {self.lens['rms_px']:.2f} px · switch to the CW-500"
            )
        if not self.lens:
            raise ValueError("Fit the lens first")
        if cmd == "freeze":
            import base64

            stamp, frame = self.frame()
            point = self.tracking.point(stamp)
            self.pending = dict(stamp=stamp, point=point)
            return dict(
                stamp=str(stamp),
                image=base64.b64encode(frame).decode(),
                message="Click the center of the interior wand marker",
            )
        if cmd == "point":
            if not self.pending or str(self.pending["stamp"]) != d["stamp"]:
                raise ValueError("Freeze a new frame")
            x, y = d["pixel"]
            if not (0 <= x < 1280 and 0 <= y < 720):
                raise ValueError("Click inside the image")
            if any(
                np.linalg.norm(np.subtract(s["point"], self.pending["point"])) < 20
                for s in self.samples
            ):
                raise ValueError("Move the wand at least 20 mm from previous samples")
            self.samples.append(dict(self.pending, pixel=[x, y]))
            self.pending = None
            self.solution = None
        elif cmd == "undo":
            if self.samples:
                self.samples.pop()
            self.solution = None
        elif cmd == "fit":
            if len(self.samples) < 9:
                raise ValueError("Collect at least nine distinct wand positions")
            pts = np.array([s["point"] for s in self.samples])
            pix = np.array([s["pixel"] for s in self.samples])
            if np.linalg.svd(pts[:-1] - pts[:-1].mean(0), compute_uv=False)[-1] < 20:
                raise ValueError(
                    "Spread wand samples across more depths and directions"
                )
            result = solve(self.lens, pts[:-1], pix[:-1])
            T = np.array(result["body_to_optical_mm"])
            q = T[:3, :3] @ pts[-1] + T[:3, 3]
            proj = cv.projectPoints(
                q,
                np.zeros(3),
                np.zeros(3),
                np.array(self.lens["camera_matrix"]),
                np.array(self.lens["distortion"]),
            )[0].ravel()
            error = float(np.linalg.norm(proj - pix[-1]))
            if q[2] <= 0 or not error <= 3:
                raise ValueError(
                    f"Last point missed by {error:.2f} px. Check clicks and coverage."
                )
            self.solution = dict(
                self.lens,
                **self.cam,
                **result,
                optics=self.settings,
                lock_focus=self.lock,
                validation_px=error,
                session=self.folder.name,
            )
            return dict(
                message=f"Fit RMS {result['registration_rms_px']:.2f} px · independent last point {error:.2f} px · ready to save"
            )
        elif cmd == "save" and self.solution:
            publish(self.cam, self.solution)
            self.save("profile", self.solution)
            return dict(
                message="Saved on spirob · close the camera before continuing",
                camera=self.cam,
            )
        else:
            raise ValueError("Fit and verify the wand points first")
        self.save("wand", self.samples)
        return dict(
            message=f"{len(self.samples)} wand points · minimum 9 including one held out"
        )


PORT = 8769
TOKEN = secrets.token_hex(24)
station = Station()
mutex = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, kind):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") != f"127.0.0.1:{PORT}" or self.path != "/":
            return self.send_error(403)
        self.send(
            Path(__file__)
            .with_name("calibrate.html")
            .read_bytes()
            .replace(b"SESSION_KEY", TOKEN.encode()),
            "text/html; charset=utf-8",
        )

    def do_POST(self):
        if (
            self.headers.get("X-Session") != TOKEN
            or self.headers.get("Origin") != f"http://127.0.0.1:{PORT}"
        ):
            return self.send_error(403)
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length < 4096:
                raise ValueError("Invalid request")
            d = json.loads(self.rfile.read(length))
            with mutex:
                if d["action"] == "preview":
                    return self.send(station.frame()[1], "image/jpeg")
                result = station.action(d)
        except Exception as exc:
            result = dict(error=str(exc))
        self.send(json.dumps(result).encode(), "application/json")


if __name__ == "__main__":
    with (Path.home() / ".spirob-experiment-hardware.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGHUP, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
            print(
                f"Open http://127.0.0.1:{PORT}/ through the SSH tunnel. Ctrl+C releases the experiment lock.",
                flush=True,
            )
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                with mutex:
                    station.close()
