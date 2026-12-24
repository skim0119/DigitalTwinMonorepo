"""Mac-side viewer: relay original JPEG frames and optionally retain them locally."""
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
import traceback
from urllib.parse import urlsplit

from lens_calibration import calibrate
from webcam import Monitor, PORT, TOKEN, ThreadingHTTPServer

ARCHIVE = Path(__file__).resolve().parents[1] / "data/archives"
LIMIT = 180


class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.owner = None
        self.video = None
        self.folder = None
        self.state = dict(phase="idle", message="")

    def start(self, pattern):
        with self.lock:
            if self.video or self.state["phase"] == "processing":
                raise ValueError("Calibration already running.")
            ARCHIVE.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(ARCHIVE).free < 2_000_000_000:
                raise ValueError("Free at least 2 GB on this Mac.")
            self.folder = Path(tempfile.mkdtemp(prefix="c920-calibration-", dir=ARCHIVE))
            self.pattern = pattern
            self.video = (self.folder / "video.mjpg").open("xb")
            self.started = time.monotonic()
            self.count = 0
            self.state = dict(phase="recording", message="Recording…")

    def append(self, jpeg):
        with self.lock:
            if not self.video:
                return
            elapsed = int(time.monotonic() - self.started)
            if elapsed >= LIMIT or (self.count % 30 == 0 and
                                     shutil.disk_usage(self.folder).free < 500_000_000):
                self.stop()
                return
            self.video.write(jpeg)
            self.count += 1
            self.state["message"] = f"● Recording {elapsed}s · {self.count} frames"

    def stop(self):
        with self.lock:
            if not self.video:
                return
            video, self.video = self.video, None
            try:
                video.close()
                metadata = dict(inner_corners=self.pattern, square_mm=25, frames=self.count,
                                elapsed_s=time.monotonic() - self.started)
                (self.folder / "capture.json").write_text(json.dumps(metadata))
            except OSError:
                self.state = dict(phase="error", message="Could not save video. Check disk space.")
                return
            self.state = dict(phase="processing", message="Checking frames…")
            threading.Thread(target=self.process).start()

    def process(self):
        def progress(n):
            self.state["message"] = f"Checking frame {n} of {self.count}"
        try:
            result = calibrate(self.folder, self.pattern, progress)
            n = len(result["frame_indices"])
            self.state = dict(phase="done", message=f"Calibrated · {n}/{self.count} views · "
                              f"{result['rms_px']:.3f} px RMS", result=result)
        except ValueError as exc:
            self.state = dict(phase="error", message=str(exc))
        except Exception:
            traceback.print_exc()
            self.state = dict(phase="error", message="Calibration failed. Original video retained.")


session = Session()


def camera_frames():
    connection = HTTPConnection("127.0.0.1", 8768, timeout=7)
    headers = {"Host": f"127.0.0.1:{PORT}"}
    try:
        connection.request("GET", "/", headers=headers)
        page = connection.getresponse()
        key = page.getheader("X-Stream-Key")
        html = page.read()
        # The original Pi viewer only embeds its stream path in the page.
        if not key:
            match = re.search(rb"feed\.src='/([A-Za-z0-9_-]+)\?", html)
            if match:
                key = match[1].decode("ascii")
        if not key:
            raise OSError("Update the Pi webcam service")
        connection.request("GET", "/" + key, headers=headers)
        stream = connection.getresponse()
        if stream.status != 200:
            raise OSError("Camera unavailable")
        while True:
            line = stream.readline(256)
            if not line:
                return
            if line.lower().startswith(b"content-length:"):
                length = int(line.split()[1])
                if not 0 < length < 5_000_000 or stream.readline(4).strip():
                    raise OSError("Invalid camera response")
                jpeg = stream.read(length)
                if len(jpeg) != length:
                    return
                yield jpeg
    finally:
        connection.close()


class Viewer(Monitor):
    local = True

    def do_POST(self):
        if (self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
                or self.headers.get("X-Viewer-Key") != TOKEN):
            return self.send_error(403)
        owner = self.headers.get("X-Session")
        with session.lock:
            try:
                if self.path != "/status":
                    if not owner or owner != session.owner:
                        raise ValueError("Start the camera first.")
                    if self.path in ("/6x9", "/5x8"):
                        session.start((6, 9) if self.path == "/6x9" else (5, 8))
                    elif self.path == "/stop":
                        session.stop()
                    else:
                        return self.send_error(404)
                response = session.state.copy()
            except (ValueError, OSError) as exc:
                response = dict(phase="error", message=str(exc))
        body = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def stream(self):
        self.connection.settimeout(4)
        first = True
        try:
            for jpeg in camera_frames():
                if first:
                    session.owner = urlsplit(self.path).query
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=ffmpeg")
                    self.end_headers()
                    first = False
                session.append(jpeg)
                self.wfile.write(b"--ffmpeg\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        finally:
            with session.lock:
                session.owner = None
                session.stop()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Viewer).serve_forever()
