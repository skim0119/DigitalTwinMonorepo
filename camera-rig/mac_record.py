"""Terminal service for full-frame laptop recordings and separate offline exports."""

import argparse
from contextlib import ExitStack
import json
import logging
import os
import signal
from pathlib import Path
import socketserver
import time
import tempfile
from uuid import UUID

import cv2 as cv
import numpy as np

from mac_control import SOCKET, request
from mac_lens import DATA, Lens
from mac_profile import profile
from timing_clip import Clip


class Stream(Clip):
    def begin(self, folder, calibration):
        folder.mkdir()
        (folder / "camera.json").write_text(json.dumps(calibration, indent=2))
        self.path = folder / "video.mjpeg"
        self.raw = self.path.open("xb")
        try:
            self.csv = (folder / "frames.csv").open("x")
            self.csv.write("frame,arrival_monotonic_ns,interval_ms\n")
        except BaseException:
            self.raw.close()
            raise
        with self.lock:
            self.error = ""
            self.count = self.elapsed = self.gap = 0
            self.active = True

    def stop(self):
        with self.lock:
            if self.active:
                self.active = False
                try:
                    with self.raw, self.csv:
                        pass
                except OSError as exc:
                    self.error = str(exc)


class Camera(Lens):
    def __init__(self, name):
        self.calibration = profile(DATA, name)
        self.serial = self.calibration["serial"]
        self.name = name
        self.clip = Stream()
        self.last = self.process = None

    def check(self):
        if (
            self.process.poll() is not None
            or not self.last
            or time.monotonic_ns() - self.last[0] > 500_000_000
        ):
            raise RuntimeError(f"{self.name} has no fresh frames")
        if self.clip.error:
            raise RuntimeError(f"{self.name} · {self.clip.error}")


class Rig:
    def __init__(self, root, cameras):
        self.root = root.resolve(strict=True)
        self.device = self.root.stat().st_dev
        self.cameras = cameras
        self.session = None

    def command(self, action, session=None):
        if action == "status":
            for cam in self.cameras:
                cam.check()
            return dict(session=self.session, cameras=[c.name for c in self.cameras])
        session = str(UUID(session))
        logging.info("%s requested · %s", action, session)
        if action == "stop":
            if session != self.session:
                raise ValueError("Session does not match active recording")
            return self.finish()
        if action != "start" or self.session:
            raise ValueError("Expected start with an idle recorder")
        if self.root.stat().st_dev != self.device:
            raise RuntimeError("Recording drive changed")
        for cam in self.cameras:
            cam.check()
            cam.calibration = profile(DATA, cam.name)
            if cam.calibration["serial"] != cam.serial:
                raise RuntimeError("Camera changed. Restart recorder.")
        self.folder = self.root / ("grab-" + session)
        self.folder.mkdir()
        self.session = session
        self.started = time.monotonic_ns()
        self.wall = time.time_ns()
        try:
            for cam in self.cameras:
                cam.clip.begin(self.folder / cam.name, cam.calibration)
            until = time.monotonic() + 2
            while not all(cam.clip.count for cam in self.cameras):
                if time.monotonic() > until:
                    raise RuntimeError("Missing first frame")
                time.sleep(0.01)
        except BaseException:
            self.finish()
            raise
        logging.info("Recording · %s", self.folder)
        return dict(session=session, folder=str(self.folder))

    def finish(self):
        results = {}
        for cam in self.cameras:
            if not cam.clip.active:
                continue
            cam.clip.stop()
            report = cam.clip.status()
            try:
                cam.check()
            except RuntimeError as exc:
                report["error"] = str(exc)
            results[cam.name] = report
            logging.info(
                "%s · %d frames · %.2f fps · %s",
                cam.name,
                report["frames"],
                report["fps"],
                report["error"] or "closed",
            )
        report = dict(
            session=self.session,
            folder=str(self.folder),
            cameras=results,
            monotonic_ns=self.started,
            unix_ns=self.wall,
            closed_ns=time.monotonic_ns(),
        )
        self.session = None
        (self.folder / "recording.json").write_text(json.dumps(report, indent=2))
        logging.info("Finished · %s", self.folder)
        return report


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(5)
        try:
            result = self.server.rig.command(**json.loads(self.rfile.readline(4096)))
        except Exception as exc:
            logging.error("%s", exc)
            result = dict(error=str(exc))
        self.wfile.write(json.dumps(result).encode() + b"\n")


def serve(root, names):
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    cameras = [Camera(name) for name in names]
    if len({cam.serial for cam in cameras}) != len(names):
        raise ValueError("Duplicate camera serial")
    rig = Rig(root, cameras)
    with ExitStack() as stack:
        server = socketserver.UnixStreamServer(str(SOCKET), Handler)
        stack.callback(SOCKET.unlink, missing_ok=True)
        stack.enter_context(server)
        os.chmod(SOCKET, 0o600)
        server.rig = rig
        server.timeout = 1
        for cam in cameras:
            cam.start()
            stack.callback(cam.close)
            until = time.monotonic() + 8
            while not cam.last and time.monotonic() < until:
                time.sleep(0.05)
            cam.check()
            logging.info("Connected · %s · %s", cam.name, cam.serial)
        logging.info("Ready · %s", rig.root)
        previous = ""
        try:
            while True:
                server.handle_request()
                try:
                    rig.command("status")
                    if previous:
                        logging.info("Frames resumed")
                    previous = ""
                except RuntimeError as exc:
                    if str(exc) != previous:
                        logging.error("%s", exc)
                    previous = str(exc)
        finally:
            if rig.session:
                rig.finish()


def export(folder):
    data = json.loads((folder / "camera.json").read_text())
    K = np.array(data["camera_matrix"], float)
    maps = cv.initUndistortRectifyMap(
        K, np.array(data["distortion"]), None, K, (1280, 720), cv.CV_16SC2
    )
    x, y, w, h = data.get("roi") or (0, 0, 1280, 720)
    source = cv.VideoCapture(str(folder / "video.mjpeg"))
    dest = Path(tempfile.mkdtemp(prefix="export-", dir=folder))
    count = 0
    try:
        while True:
            ok, frame = source.read()
            if not ok:
                break
            corrected = cv.remap(frame, *maps, cv.INTER_LINEAR)
            if not cv.imwrite(
                str(dest / f"{count:06d}.png"), corrected[y : y + h, x : x + w]
            ):
                raise OSError("Failed to export frame")
            count += 1
    finally:
        source.release()
    with (folder / "frames.csv").open() as stamps:
        if not count or count != sum(1 for _ in stamps) - 1:
            raise ValueError(f"Frame count mismatch in {folder}")
    dest.rename(folder / "corrected")
    print(folder / "corrected", count, "frames")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    run = commands.add_parser("serve")
    run.add_argument("root", type=Path)
    run.add_argument("names", nargs="+")
    commands.add_parser("status")
    for action in ("start", "stop"):
        commands.add_parser(action).add_argument("session")
    commands.add_parser("export").add_argument("root", type=Path)
    args = cli.parse_args()
    if args.action == "serve":
        try:
            serve(args.root, args.names)
        except KeyboardInterrupt:
            pass
    elif args.action == "export":
        for file in sorted(args.root.rglob("recording.json")):
            for name in json.loads(file.read_text())["cameras"]:
                if not name.startswith("arm_webcam_") or Path(name).name != name:
                    raise ValueError(f"Unexpected camera folder {name}")
                if not (file.parent / name / "corrected").exists():
                    export(file.parent / name)
    else:
        print(
            json.dumps(request(args.action, getattr(args, "session", None)), indent=2)
        )
