"""HTTP contract and shared assets for the SpiRob debug panel."""
import http.client
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import re
import shutil
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
EXPERIMENT_WEB = HERE.parent / "experiment-runner" / "experiment_runner" / "web"
MAX_UPLOAD = 8 * 1024 * 1024


def runner_state(port=8000):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
    try:
        conn.request("GET", "/status")
        response = conn.getresponse()
        if response.status == 200:
            state = json.loads(response.read(256))["state"]
            if state in ("ready", "running", "paused"):
                return state
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        pass
    finally:
        conn.close()
    return "unavailable"


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(5)

    def reply(self, status, body, mime="application/json", *, frame="DENY"):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", frame)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path in ("/controls.js", "/continuous.js"):
            self.reply(200, (HERE / self.path[1:]).read_bytes(), "text/javascript")
        elif self.path in ("/experiment-panel", "/experiment-panel.css", "/experiment-panel.js"):
            name, mime = {
                "/experiment-panel": ("panel.html", "text/html; charset=utf-8"),
                "/experiment-panel.css": ("panel.css", "text/css; charset=utf-8"),
                "/experiment-panel.js": ("panel.js", "text/javascript; charset=utf-8"),
            }[self.path]
            self.reply(200, (EXPERIMENT_WEB / name).read_bytes(), mime, frame="SAMEORIGIN")
        elif self.path in ("/api/experiment/status", "/api/experiment/runs"):
            self.proxy("GET", self.path.removeprefix("/api/experiment"))
        elif re.fullmatch(r"/api/experiment/runs/[0-9a-f]{32}/result\.csv", self.path):
            self.proxy("GET", self.path.removeprefix("/api/experiment"))
        elif self.path == "/status":
            state = self.server.board.action("status", {})
            state.update(self.server.extra_status())
            if "runner" not in state:
                state["runner"] = runner_state(getattr(self.server, "experiment_port", 8000))
            self.reply(200, json.dumps(state).encode())
        else:
            self.send_error(404)

    def do_POST(self):
        url = urlsplit(self.path)
        if url.path in ("/api/experiment/validate", "/api/experiment/run"):
            if self.headers.get("X-Spirob-Experiment") != "1":
                return self.send_error(403)
            if url.query not in ("", "all-points-clouds=1") or (url.path.endswith("validate") and url.query):
                return self.reply(400, json.dumps({"error": "Invalid experiment options."}).encode())
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_UPLOAD:
                    raise ValueError("Choose a nonempty CSV no larger than 8 MiB.")
                self.connection.settimeout(15)
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError("Incomplete upload.")
            except (OSError, ValueError) as error:
                return self.reply(400, json.dumps({"error": str(error)}).encode())
            path = url.path.removeprefix("/api/experiment")
            if url.query:
                path += "?" + url.query
            return self.proxy("POST", path, data)
        if self.path not in ("/start", "/stop", "/control"):
            return self.send_error(404)
        if self.headers.get("X-Debug-Board") != "1":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 1024:
                raise ValueError("Invalid request length")
            values = json.loads(self.rfile.read(size))
            if not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
                raise ValueError("Expected text fields")
            state = self.server.board.action(self.path[1:], values)
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, json.dumps({"error": str(error)}).encode())
        except (OSError, RuntimeError) as error:
            self.reply(409, json.dumps({"error": str(error)}).encode())
        else:
            self.reply(200, json.dumps(state).encode())

    def proxy(self, method, path, data=None):
        """Forward only the local runner's experiment endpoints, including long runs."""
        conn = http.client.HTTPConnection("127.0.0.1", getattr(self.server, "experiment_port", 8000), timeout=5)
        headers = {"Accept": "application/json"}
        is_run = method == "POST" and urlsplit(path).path == "/run"
        if is_run:
            headers["Prefer"] = "return=minimal"
        if data is not None:
            headers["Content-Type"] = "text/csv"
            if filename := self.headers.get("X-Experiment-Filename"):
                headers["X-Experiment-Filename"] = filename
        try:
            conn.request(method, path, body=data, headers=headers)
            if is_run and conn.sock:
                conn.sock.settimeout(None)
            response = conn.getresponse()
        except (OSError, http.client.HTTPException, ValueError):
            conn.close()
            return self.reply(502, json.dumps({"error": "Experiment runner unavailable."}).encode())
        try:
            self.send_response(response.status)
            for name in ("Content-Type", "Content-Length", "Content-Disposition"):
                if value := response.getheader(name):
                    self.send_header(name, value)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            shutil.copyfileobj(response, self.wfile)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()

    def log_request(self, code="-", size="-"):
        if self.path not in ("/status", "/api/experiment/status", "/api/experiment/runs") or code != 200:
            super().log_request(code, size)
