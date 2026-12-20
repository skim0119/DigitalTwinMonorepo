"""Direct sensor monitoring for the virtual rig."""
import json
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit


def snapshot(shared, mocap, robot, settings):
    with shared.lock:
        data = dict(
            owner=shared.owner,
            true_load_kgf=shared.true_kgf.tolist(),
            measured_load_kgf=shared.measured_kgf.tolist(),
            targets_kgf=list(shared.targets),
            position_steps=shared.steps.astype(int).tolist(),
            rate_steps_s=shared.rate.tolist(),
            sensor_age_s=max(0.0, time.monotonic() - shared.sensor_time) if shared.sensor_time else None,
            realtime_factor=shared.realtime_factor,
            fault=shared.fault,
        )
    with mocap.latest_lock:
        poses = mocap.latest
        received = mocap.latest_received_s
    data.update(sim_time_s=robot.sim_time, poses=poses,
                marker_names=list(settings["mocap"]["markers"]),
                mocap_frame=settings["mocap"]["frame"],
                ports=settings.get("runtime", {}).get("ports"),
                mocap_age_s=max(0.0, time.monotonic() - received) if received else None,
                load_latency_s=settings["load_cell"]["latency_s"],
                mocap_latency_s=settings["mocap"]["latency_s"])
    return data


def monitor_handler(shared, mocap, robot, settings):
    class Monitor(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        data = json.dumps(snapshot(shared, mocap, robot, settings), allow_nan=False)
                        self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.1)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                return
            if path == "/markers":
                data = Path(__file__).with_name("markers.html").read_bytes()
                content_type = "text/html; charset=utf-8"
            elif path == "/api/status":
                data = json.dumps(snapshot(shared, mocap, robot, settings), allow_nan=False).encode()
                content_type = "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_request(self, code="-", size="-"):
            if self.path != "/api/status":
                super().log_request(code, size)

    return Monitor
