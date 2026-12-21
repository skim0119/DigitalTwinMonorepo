"""Direct sensor monitoring for the virtual rig."""
import json
import time
from http.server import BaseHTTPRequestHandler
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
    data.update(sim_time_s=robot.sim_time, poses=mocap.latest,
                ports=settings.get("runtime", {}).get("ports"),
                mocap_age_s=max(0.0, time.monotonic() - mocap.latest_received_s) if mocap.latest_received_s else None,
                load_latency_s=settings["load_cell"]["latency_s"],
                mocap_latency_s=settings["mocap"]["latency_s"])
    return data


def monitor_handler(shared, mocap, settings, stopping):
    class Monitor(BaseHTTPRequestHandler):
        timeout = 10  # Release the handler if a monitor stops reading.

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while not stopping.is_set():
                        data = json.dumps(snapshot(shared, mocap, mocap.robot, settings), allow_nan=False)
                        self.wfile.write(f"data: {data}\n\n".encode())
                        self.wfile.flush()
                        stopping.wait(0.1)
                except (BrokenPipeError, ConnectionResetError, TimeoutError):
                    pass
                return
            if path != "/api/status":
                return self.send_error(404)
            data = json.dumps(snapshot(shared, mocap, mocap.robot, settings), allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_request(self, code="-", size="-"):
            if self.path != "/api/status":
                super().log_request(code, size)

    return Monitor
