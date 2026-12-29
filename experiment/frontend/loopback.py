"""Loopback-only Vite assets and same-origin JSON requests for rig workstations."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path


def serve(port, dist, title, dispatch, *, limit=32768, marker_path=None):
    host = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            try:
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # A preview can finish after the browser closes.

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(403)
            if self.path == "/markers.svg" and marker_path:
                file = marker_path()
                if file:
                    return self.reply(file.read_bytes(), "image/svg+xml")
            path = self.path.partition("?")[0]
            if path == "/":
                return self.reply((dist / "index.html").read_bytes(), "text/html")
            file = dist / "assets" / Path(path).name
            kind = {".js": "text/javascript", ".css": "text/css"}.get(file.suffix)
            if not kind or path != "/assets/" + file.name or not file.is_file():
                return self.send_error(404)
            self.reply(file.read_bytes(), kind)

        def do_POST(self):
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin") != "http://" + host
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.send_error(403)
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= limit:
                    return self.send_error(413)
                result = dispatch(self.path, json.loads(self.rfile.read(size)))
                body = json.dumps(result, allow_nan=False).encode()
            except Exception as exc:
                return self.reply(
                    json.dumps(dict(error=str(exc))).encode(), "application/json", 400
                )
            self.reply(body, "application/json")

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"{title}  http://{host}/", flush=True)
        server.serve_forever()
