"""Loopback-only, single-viewer C920 monitor. No recording or motor access."""
import secrets
import select
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

PORT = 8766
TOKEN = secrets.token_urlsafe()
BUSY = threading.Lock()
PAGE = Path(__file__).with_name("webcam.html").read_bytes().replace(b"STREAM_TOKEN", TOKEN.encode())


class Monitor(BaseHTTPRequestHandler):
    local = False

    def log_request(self, *args):
        pass  # Keep stream capabilities out of access logs.

    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.send_error(403)
        if self.path == "/":
            self.send_response(200)
            self.send_header("X-Stream-Key", TOKEN)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(PAGE.replace(b"LOCAL_VIEWER", str(self.local).lower().encode()))
            return
        if urlsplit(self.path).path != "/" + TOKEN:
            return self.send_error(404)
        if not BUSY.acquire(blocking=False):
            return self.send_error(409)
        try:
            self.stream()
        except (OSError, subprocess.SubprocessError):
            self.close_connection = True
        finally:
            BUSY.release()

    def stream(self):
        command = [
            "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "v4l2",
            "-input_format", "mjpeg", "-video_size", "1280x720",
            "-framerate", "15", "-i", "/dev/video0", "-c:v", "copy",
            "-f", "mpjpeg", "-",
        ]
        self.connection.settimeout(4)
        with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=0) as camera:
            try:
                first = True
                while True:
                    ready, _, _ = select.select([camera.stdout, self.connection], [], [], 5)
                    if self.connection in ready or not ready:
                        return
                    chunk = camera.stdout.read(65536)
                    if not chunk:
                        return
                    if first:
                        self.send_response(200)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=ffmpeg")
                        self.end_headers()
                        first = False
                    self.wfile.write(chunk)
            finally:
                camera.kill()


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", PORT), Monitor).serve_forever()
