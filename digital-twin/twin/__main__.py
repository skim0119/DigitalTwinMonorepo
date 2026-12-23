"""Launch one simulated rig, its experiment server, debug board and viewer."""
import argparse
import json
import logging
import os
import signal
import threading
import time
from collections import deque
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path

import newton
import numpy as np
import viser
import warp as wp
from board_http import Handler as BoardHandler
from environment import colliders, scene_data
from instrumentation import Plant
from rotations import inverse, rotate
from scene_tui import serve_scene
from simulation import build_simulation
from spirob.config import load_config
from spirob.twin_config import load_settings, motor_mapping
from viewer.environment_editor import EnvironmentEditor
from viewer.interactive import InteractiveView
from viewer.model_selector import ModelSelector
from viewer.replay import ReplayDownload

from .board import Board
from .control import Actuator, Feedback, Shared
from .experiment import TwinExperiments, upload_handler
from .mocap import Mocap
from .monitor import monitor_handler


def serve(stack, address, handler, *, board=None):
    server = stack.enter_context(ThreadingHTTPServer(address, handler))
    if board is not None:
        server.board = board
        server.extra_status = dict
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    stack.callback(worker.join)
    stack.callback(server.shutdown)
    return server


class TwinDisplay:
    def __init__(self, view, mocap, shared):
        self.view, self.mocap, self.shared = view, mocap, shared
        self.speed = view.server.gui.add_markdown("**Simulation speed:** waiting for data", order=-1000)
        self.pose_plots = None
        if mocap.settings["markers"]:
            from .pose_plots import PosePlots
            self.pose_plots = PosePlots(view.server.gui, mocap.settings)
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
        if self.pose_plots:
            self.pose_plots.update(self.view.robot.sim_time, mocap.latest)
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


def main(*, study=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/digital-twin.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--settings", default="/repo/digital-twin/settings.json")
    parser.add_argument("--runs", default="/repo/data/digital-twin/runs")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--debug-port", type=int, default=8010)
    parser.add_argument("--monitor-port", type=int, default=5050)
    parser.add_argument("--experiment-port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    settings = load_settings(args.settings)
    keep_runs = settings.get("runtime", {}).get("experiment_keep_runs")
    if keep_runs is None:
        defaults = json.loads((Path(__file__).resolve().parents[1] / "settings.json").read_text())
        keep_runs = defaults["runtime"]["experiment_keep_runs"]
    if type(keep_runs) is not int or keep_runs < 0:
        raise ValueError("runtime.experiment_keep_runs must be a nonnegative integer")
    cfg = load_config(args.config)
    cfg["solver"]["device"] = args.device
    pins = json.loads(Path("/repo/pins.json").read_text())
    metadata = dict(model=cfg, model_config=str(Path(args.config).resolve()),
                    twin_settings=settings, pins=pins, device=args.device,
                    revision=os.environ.get("TWIN_REVISION", "unknown"),
                    clock="wall", calibrated=False, scene=scene_data(()))
    with wp.ScopedDevice(args.device), ExitStack() as stack:
        robot = build_simulation(cfg)
        metadata["device"] = cfg["solver"]["device"]
        shared = Shared()
        feedback = Feedback(shared, settings["load_cell"], settings["seed"])
        stack.callback(feedback.close)
        actuator = Actuator(shared, pins, feedback, supported=len(robot.tendon_angles) == 6)
        stack.callback(lambda: actuator.release(actuator.owner))
        runner = TwinExperiments(args.runs, actuator, metadata)
        stack.callback(runner.close)
        mocap = Mocap(robot, runner, settings["mocap"], settings["seed"] + 1)
        experiment_config = "/repo/experiment-runner/experiment_runner/config.ini"
        mapping = motor_mapping(experiment_config)
        plant = Plant(robot, settings["motor"], mapping)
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
        view = InteractiveView(robot, server, model_viewer=model_viewer,
                               csv_controls=False, tendon_controls=False)
        selector = ModelSelector(server.gui, args.config) if model_viewer is None else None
        display = TwinDisplay(view, mocap, shared)
        replay = ReplayDownload(server.gui, cfg, settings=settings,
                                mapping=mapping if actuator.supported else None)
        original_reset = view.reset

        def reset():
            with actuator.lock:
                if actuator.owner is not None:
                    return
                actuator.origin.fill(0)
                plant.reset()
                replay.reset()
                original_reset()
                mocap.pending.clear()
                with shared.lock:
                    had_fault = shared.fault is not None
                    shared.fault = None
                    shared.true_kgf.fill(0)
                if had_fault:
                    view.paused.value = False
        view.reset = reset

        def rebuild_locked(assets, model_path=None):
            nonlocal robot, cfg
            objects = colliders(assets)
            candidate = load_config(model_path) if model_path else cfg
            candidate["solver"]["device"] = args.device
            updated = build_simulation(candidate, scene_objects=objects)
            if (updated.n != robot.n or not np.array_equal(updated.tendon_angles, robot.tendon_angles)
                    or not np.allclose(updated.radii, robot.radii)
                    or not np.allclose(updated.link_half_lengths, robot.link_half_lengths)):
                raise ValueError("Arm geometry differs. Restart with the selected config.")
            if objects or model_path:
                # Compile collision kernels before an experiment can start its clock.
                # The normal reset below discards this warm-up frame.
                updated.advance_frame()
                wp.synchronize_device(candidate["solver"]["device"])
            if model_viewer is not None:
                model_viewer.set_model(updated.model)
            robot = plant.robot = mocap.robot = view.robot = updated
            if model_path:
                cfg = replay.model = candidate
                metadata.update(model=cfg, model_config=str(model_path), device=cfg["solver"]["device"])
            metadata["scene"] = scene_data(assets)
            timings.clear()
            paused = view.paused.value
            reset()
            view.paused.value = paused

        def apply_scene(assets):
            with runner.lock, actuator.lock:
                if (actuator.owner is not None or not view.paused.value
                        or (runner.worker and runner.worker.is_alive())):
                    raise RuntimeError("Pause the idle twin before applying a scene")
                rebuild_locked(assets)

        editor = EnvironmentEditor(view, apply_scene)
        serve_scene(stack, editor)

        def switch_model(path):
            if board.active and not board.stopping:
                board.handle("stop", {})
            with runner.lock, actuator.lock:
                if runner.worker and runner.worker.is_alive():
                    runner.cancel.set()
                    return False
                if board.active or actuator.owner is not None:
                    return False
                selector.status.content = f"Loading **{selector.switching}**…"
                rebuild_locked(editor.active, path)
                return True

        # Optional local study owns the simulated rig until it returns to the
        # regular viewer. Reserve it before exposing either controller.
        if study:
            if not selector or not actuator.supported:
                raise ValueError("Viewer studies require a six-tendon force model")
            actuator.study = shared.owner = "Simulation study"
        board_server = serve(stack, ("0.0.0.0", args.debug_port), BoardHandler, board=board)
        board_server.experiment_port = args.experiment_port
        serve(stack, ("0.0.0.0", args.experiment_port),
              upload_handler(runner, experiment_config, keep_runs=keep_runs))
        serve(stack, ("0.0.0.0", args.monitor_port),
              monitor_handler(shared, mocap, settings, stopping))
        logging.info("Twin ready. Viewer %s, experiment %s, debug %s, monitor %s",
                     args.port, args.experiment_port, args.debug_port, args.monitor_port)

        if study:
            try:
                study(view, editor, display, selector, plant, stopping, board.process)
            except Exception:
                logging.exception("Study stopped. Returning to normal simulation.")
            finally:
                view.robot = mocap.robot = plant.robot
                view.reset_requested.clear()
                selector.choice.disabled = False
                selector.status.content = f"Active: **{selector.active}**"
                reset()
                with shared.lock:
                    shared.owner = shared.realtime_factor = None
                    shared.steps.fill(0)
                    shared.rate.fill(0)
                actuator.study = None
        last_render = 0.0
        timings = deque()
        deadline = time.monotonic()
        while not stopping.is_set() and (model_viewer is None or model_viewer.is_running()):
            start = time.monotonic()
            replay.process(metadata["scene"])
            try:
                board.process()
            except RuntimeError as error:
                logging.error("Debug session stopped: %s", error)
            if view.reset_requested.is_set():
                view.reset_requested.clear()
                if actuator.owner is None:
                    reset()

            busy = actuator.owner is not None
            if busy and view.paused.value:
                view.paused.value = False
            view.reset_button.disabled = busy
            view.paused.disabled = busy
            editor.process(busy or bool(runner.worker and runner.worker.is_alive())
                           or bool(selector and selector.switching))
            if selector:
                blocked = "Finish editing the scene first." if editor.editing else ""
                selector.process(blocked, switch_model)
                busy = actuator.owner is not None
            try:
                if not shared.fault:
                    if not actuator.supported:
                        before = robot.sim_time
                        view.frame()
                        if robot.sim_time > before:
                            replay.record(start, robot.applied_tensions)
                        mocap.update(start)
                    elif not view.paused.value or busy:
                        status = actuator.status()
                        steps = np.array([row[1] for row in status], dtype=float)
                        loads = plant.advance(start, steps)
                        replay.record(start, steps)
                        with shared.lock:
                            shared.true_kgf = loads
                            shared.steps = steps
                            shared.rate = np.array([row[2] for row in status], dtype=float)
                        mocap.update(time.monotonic())
                    else:
                        mocap.update(start)
            except RuntimeError as error:
                logging.error("Simulation stopped: %s", error)
                with shared.lock:
                    shared.fault = str(error)
                actuator.release(actuator.owner)
                view.paused.value = True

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
                    editor.render()
                display.update()
                last_render = now
            deadline = max(deadline + robot.frame_dt, time.monotonic() - 0.1)
            time.sleep(max(0, deadline - time.monotonic()))


if __name__ == "__main__":
    main()
