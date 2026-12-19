"""Launch one simulated rig, its experiment server, debug board and viewer."""
import argparse
from collections import deque
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import signal
import threading
import time

import newton
import numpy as np
import viser
import warp as wp

from board_http import Handler as BoardHandler
from rotations import inverse, rotate
from simulation import TENDON_ORDER, build_simulation
from spirob.config import load_config
from spirob.data import NEWTONS_PER_KGF
from visualization.interactive import InteractiveView

from .board import Board
from .config import load_settings
from .control import Actuator, Feedback, Shared
from .experiment import TwinExperiments, upload_handler
from .monitor import monitor_handler
from .plant import Mocap, Plant


def serve(stack, address, handler, *, board=None):
    server = ThreadingHTTPServer(address, handler)
    server.daemon_threads = True
    if board is not None:
        server.board = board
        server.extra_status = dict
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    def close():
        server.shutdown()
        server.server_close()
        worker.join()
    stack.callback(close)
    return server


class TwinDisplay:
    def __init__(self, view, mocap, shared):
        self.view, self.mocap, self.shared = view, mocap, shared
        self.speed = view.server.gui.add_markdown("**Simulation speed:** waiting for data", order=-1000)
        with view.server.gui.add_folder("Virtual sensors and motors"):
            self.info = view.server.gui.add_markdown("Waiting for simulated sensor data.")
            self.show_markers = view.server.gui.add_checkbox("Show measured mocap markers", initial_value=True)
        self.markers = {
            name: view.server.scene.add_icosphere(
                f"/mocap/{name}", radius=0.004, color=(255, 130, 20), visible=False)
            for name in mocap.settings["markers"]
        }

    def update(self):
        mocap = self.mocap
        for name, marker in self.markers.items():
            pose = mocap.latest.get(name)
            marker.visible = bool(pose is not None and self.show_markers.value)
            if marker.visible:
                # Measured positions are in the capture frame. Render them in model coordinates.
                marker.position = rotate(inverse(mocap.frame_q),
                                         np.asarray(pose[:3]) - mocap.translation)
        with self.shared.lock:
            true = self.shared.true_kgf.copy()
            load = self.shared.measured_kgf.copy()
            steps = self.shared.steps.copy()
            target = list(self.shared.targets)
            owner = self.shared.owner or "idle"
            fault = self.shared.fault
            speed = self.shared.realtime_factor
        self.speed.content = ("**Simulation speed:** waiting for data" if speed is None else
                              f"**Simulation speed:** {speed:.2f}× real time")
        lines = ["Motor | Target kgf | True kgf | Sensor kgf | Steps",
                 "--- | ---: | ---: | ---: | ---:"]
        for i in range(6):
            desired = "—" if target[i] is None else f"{target[i]:.2f}"
            lines.append(f"{i} | {desired} | {true[i]:.2f} | {load[i]:.2f} | {int(steps[i])}")
        message = f"**Simulation fault:** {fault}. Reset the arm.  \n" if fault else ""
        self.info.content = message + f"**Control:** {owner}  \n" + "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/digital-twin.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--settings", default="/repo/digital-twin/settings.json")
    parser.add_argument("--runs", default="/repo/data/digital-twin/runs")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--debug-port", type=int, default=8010)
    parser.add_argument("--monitor-port", type=int, default=8020)
    parser.add_argument("--experiment-port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    settings = load_settings(args.settings)
    cfg = load_config(args.config)
    cfg["solver"]["device"] = args.device
    pins = json.loads(Path("/repo/pins.json").read_text())
    metadata = dict(model=cfg, model_config=str(Path(args.config).resolve()),
                    twin_settings=settings, pins=pins, device=args.device,
                    revision=os.environ.get("TWIN_REVISION", "unknown"),
                    clock="wall", calibrated=False)
    with wp.ScopedDevice(args.device), ExitStack() as stack:
        robot = build_simulation(cfg)
        shared = Shared()
        feedback = Feedback(shared, settings["load_cell"], settings["seed"])
        stack.callback(feedback.close)
        actuator = Actuator(shared, pins, feedback, supported=len(robot.tendon_angles) == 6)
        stack.callback(lambda: actuator.release(actuator.owner))
        runner = TwinExperiments(args.runs, actuator, metadata)
        stack.callback(runner.close)
        mocap = Mocap(robot, runner, settings["mocap"], settings["seed"] + 1)
        plant = Plant(robot, shared, settings["motor"])
        board = Board(actuator, shared, mocap, args.runs)
        stack.callback(board.close)

        if hasattr(robot, "cables"):
            model_viewer = newton.viewer.ViewerViser(host="0.0.0.0", port=args.port)
            model_viewer.set_model(robot.model)
            server = model_viewer.server
            stack.callback(model_viewer.close)
        else:
            model_viewer = None
            server = viser.ViserServer(host="0.0.0.0", port=args.port)
            stack.callback(server.stop)
        view = InteractiveView(robot, server, model_viewer=model_viewer, actuator=cfg.get("actuation"))
        display = TwinDisplay(view, mocap, shared)
        original_reset = view.reset

        def reset():
            with actuator.lock:
                if actuator.owner not in (None, "viewer"):
                    return
                actuator.release("viewer")
                actuator.origin.fill(0)
                plant.reset()
                original_reset()
                mocap.pending.clear()
                with shared.lock:
                    had_fault = shared.fault is not None
                    shared.fault = None
                    shared.true_kgf.fill(0)
                if had_fault:
                    view.paused.value = False
        view.reset = reset

        serve(stack, ("0.0.0.0", args.debug_port), BoardHandler, board=board)
        serve(stack, ("0.0.0.0", args.experiment_port),
              upload_handler(runner, "/repo/experiment-runner/experiment_runner/config.ini"))
        serve(stack, ("0.0.0.0", args.monitor_port),
              monitor_handler(shared, mocap, robot, settings))
        logging.info("Twin ready. Viewer %s, experiment %s, debug %s, monitor %s",
                     args.port, args.experiment_port, args.debug_port, args.monitor_port)

        last_render = 0.0
        zero_since = None
        timings = deque()
        deadline = time.monotonic()
        while not stopping.is_set() and (model_viewer is None or model_viewer.is_running()):
            start = time.monotonic()
            try:
                board.process()
            except RuntimeError as error:
                logging.error("Debug session stopped: %s", error)
            owner = actuator.owner
            if owner in (None, "viewer"):
                view.actuation.process()
                if view.reset_requested.is_set():
                    view.reset_requested.clear()
                    reset()
                if actuator.supported:
                    if view.actuation.data is not None:
                        values = view.actuation.values_at(robot.sim_time + robot.frame_dt)
                    else:
                        values = np.array([slider.value for slider in view.sliders])
                    if actuator.owner is None and not shared.fault and (np.any(values > 0) or view.actuation.data is not None):
                        try:
                            if hasattr(robot, "cables"):
                                actuator.acquire_manual("viewer")
                            else:
                                actuator.acquire("viewer")
                        except RuntimeError as error:
                            view.actuation.status.content = f"Control unavailable: {error}"
                    if actuator.owner == "viewer":
                        try:
                            if hasattr(robot, "cables"):
                                positions = np.zeros(6)
                                positions[list(TENDON_ORDER)] = values * settings["motor"]["steps_per_mm"]
                                actuator.manual_move(positions, robot.frame_dt)
                            else:
                                targets = np.zeros(6)
                                targets[list(TENDON_ORDER)] = values / NEWTONS_PER_KGF
                                actuator.command("viewer", targets)
                            status = actuator.status()
                            if np.all(values == 0) and view.actuation.data is None:
                                if zero_since is None:
                                    zero_since = start
                                if (start - zero_since > 0.5 and
                                    max(shared.true_kgf) < 0.03 and
                                    max(abs(row[2]) for row in status) < 1):
                                    actuator.release("viewer")
                            else:
                                zero_since = None
                        except RuntimeError as error:
                            actuator.release("viewer")
                            logging.error("Viewer control stopped: %s", error)
                else:
                    # Models with another tendon count remain usable in the original viewer.
                    view.frame()
            else:
                view.reset_requested.clear()

            busy = actuator.owner not in (None, "viewer")
            if actuator.owner is not None and view.paused.value:
                view.paused.value = False
            for widget in (*view.sliders, view.zero_button, view.reset_button,
                           view.actuation.upload, view.actuation.clear, view.paused):
                widget.disabled = busy or (view.actuation.data is not None and
                                            (widget in view.sliders or widget is view.zero_button))
            view.paused.disabled = actuator.owner is not None
            try:
                if not shared.fault:
                    if not actuator.supported:
                        mocap.update(start)
                    elif not view.paused.value or busy:
                        plant.advance(start, actuator.status())
                        mocap.update(time.monotonic())
                    else:
                        mocap.update(start)
            except RuntimeError as error:
                logging.error("Simulation stopped: %s", error)
                with shared.lock:
                    shared.fault = str(error)
                actuator.release(actuator.owner)
                view.paused.value = True

            view.pose_download.process()
            view.video_download.process()
            now = time.monotonic()
            timings.append((now, robot.sim_time))
            while len(timings) > 1 and timings[1][0] < now - 2:
                timings.popleft()
            if len(timings) > 1 and now > timings[0][0]:
                with shared.lock:
                    shared.realtime_factor = max(0.0, (robot.sim_time - timings[0][1]) /
                                                    (now - timings[0][0]))
            render_interval = 0.1 if server.get_clients() else 1.0
            if now - last_render >= render_interval:
                if not shared.fault:
                    view.record_response()
                    view.render()
                display.update()
                last_render = now
            deadline = max(deadline + robot.frame_dt, time.monotonic() - 0.1)
            time.sleep(max(0, deadline - time.monotonic()))


if __name__ == "__main__":
    main()
