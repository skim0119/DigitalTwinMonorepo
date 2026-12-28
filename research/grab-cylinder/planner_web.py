"""Loopback HTTP adapter for the planning and experiment workspaces."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import planner_session
import rig
import twin_compute
import waypoints
from experiment_session import ExperimentSession
from planner_session import SIMULATION_ROUTES

HERE = Path(__file__).parent
DIST = HERE / "frontend" / "dist"


class Planner(ExperimentSession):
    def dispatch(self, path, data):
        if self.point and path.startswith("/simulation/"):
            route = path.removeprefix("/simulation")
            if route not in SIMULATION_ROUTES:
                raise ValueError("Simulation only.")
            if route == "/refine" or (route == "/mpc" and data.get("refine") is True):
                if not self.lock.acquire(False):
                    raise ValueError("Wait for the current rig operation to finish.")
                try:
                    return self.preview.dispatch(route, data)
                finally:
                    self.lock.release()
            return self.preview.dispatch(route, data)
        if path == "/info":
            return dict(
                algorithms=planner_session.ALGORITHMS.copy(),
                waypoint_limits=dict(
                    count=waypoints.MAX_POINTS, peak=rig.POINT_TARGET, preload=rig.PRELOAD
                ),
                point=self.point,
                point_protocol=rig.POINT_PID if self.point else None,
                workspace=str(self.workspace) if self.point else None,
                defaultWorkspace=str(self.ui.DATA) if self.point else None,
                tip_tracking=self.point,
                physical_optimize=self.point and planner_session.PHYSICAL_OPTIMIZE,
                profiles=True,
                last_edit=self.last_edit() if self.point else None,
                trash=self.history(trash=True) if self.point else [],
                recordings=self.history() if self.point else [],
                cameras=self.video_ids,
                recording_options=self.point,
            )
        if path == "/twin":
            return twin_compute.remote(data["server"])
        return super().dispatch(path, data)


def serve(args, ui):
    planner = Planner(args, ui)
    if not (DIST / "index.html").is_file():
        raise SystemExit("Run npm ci && npm run build in research/grab-cylinder/frontend")
    host = f"127.0.0.1:{args.port}"

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.send_error(403)
            if (
                self.path == "/markers.svg"
                and planner.job
                and "clip_targets" in planner.job["geometry"]
            ):
                file = planner.guide_path()
                return self.reply(file.read_bytes(), "image/svg+xml")
            path = self.path.partition("?")[0]
            if path == "/":
                return self.reply((DIST / "index.html").read_bytes(), "text/html")
            file = DIST / "assets" / Path(path).name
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
                if not 0 < size <= 32768:
                    return self.send_error(413)
                result = planner.dispatch(self.path, json.loads(self.rfile.read(size)))
                body = json.dumps(result, allow_nan=False).encode()
            except Exception as exc:
                return self.reply(
                    json.dumps(dict(error=str(exc))).encode(), "application/json", 400
                )
            self.reply(body, "application/json")

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Grasp planner  http://{host}/", flush=True)
        server.serve_forever()
