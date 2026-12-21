"""Reuse the debug-board UI with the twin's simulated rig."""
from concurrent.futures import Future, TimeoutError
import logging
from queue import Empty, SimpleQueue
import secrets
import threading
import time

from continuous_control import ContinuousTargets, parse_continuous
from homing import BACKOFF_MARGIN_KGF, SOFT_LIMIT_KGF
from spirob.data import NEWTONS_PER_KGF
from spirob.geometry import MAX_TENDON_FORCE_N
from xbox_controller_6motors import MAX_STEP_RATE, TAP_STEPS

from .homing import posture, run_homing


class Board:
    def __init__(self, actuator, shared, mocap, runs):
        self.actuator, self.shared = actuator, shared
        self.mocap, self.runs = mocap, runs
        self.requests = SimpleQueue()
        self.finished = SimpleQueue()
        self.session = None
        self.tool = None
        self.active = False
        self.stopping = False
        self.exit = None
        self.result = None
        self.targets = [0.0] * 6
        self.locked = [True] * 6
        self.controls = None
        self.cancel = threading.Event()
        self.home_thread = None
        self.start_steps = [0] * 6
        self.jog_rate = min(MAX_STEP_RATE, actuator.calibration.max_step_rate)
        self.jog_pending = None
        self.limit = min(actuator.calibration.max_force_kgf, MAX_TENDON_FORCE_N / NEWTONS_PER_KGF)
        self.state_lock = threading.RLock()
        self.refresh_stop = threading.Event()
        self.refresh_thread = threading.Thread(target=self.refresh, name="twin-debug-refresh", daemon=True)
        self.refresh_thread.start()

    def action(self, action, values):
        reply = Future()
        self.requests.put((action, values, reply))
        try:
            return reply.result(timeout=5)
        except TimeoutError:
            reply.cancel()
            raise RuntimeError("Simulator is busy") from None

    def process(self):
        while True:
            try:
                result, error = self.finished.get_nowait()
            except Empty:
                break
            with self.state_lock:
                self.active = False
                self.stopping = False
                self.result = error or result
                self.exit = 0 if result == "homed" and error is None else 1
        while True:
            try:
                action, values, reply = self.requests.get_nowait()
            except Empty:
                break
            if reply.set_running_or_notify_cancel():
                try:
                    reply.set_result(self.handle(action, values))
                except Exception as error:
                    reply.set_exception(error)
        with self.state_lock:
            if self.active and self.tool == "jog":
                try:
                    self.actuator.home_ready("debug-board")
                    if self.jog_pending is not None:
                        motor, direction, target, renewal = self.jog_pending
                        position = self.actuator.status()[motor][1]
                        if direction * (target - position) <= 0:
                            self.jog_pending = None
                        elif time.monotonic() >= renewal:
                            self.actuator.jog("debug-board", motor, direction, TAP_STEPS, self.jog_rate, target=target)
                            self.jog_pending = (motor, direction, target, time.monotonic() + 0.1)
                except Exception as error:
                    self.actuator.release("debug-board")
                    self.active = False
                    self.jog_pending = None
                    self.exit = 1
                    self.result = str(error)

    def refresh(self):
        # Controller commands expire after 350 ms. Keep their refresh and target
        # decay independent of potentially slow physics and viewer frames.
        while not self.refresh_stop.wait(self.actuator.interval):
            with self.state_lock:
                if not self.active or self.tool not in ("pid", "continuous"):
                    continue
                try:
                    if self.tool == "continuous":
                        self.controls.apply(self.targets, self.limit, [])
                    self.actuator.command("debug-board",
                                          [v if locked else None for v, locked in zip(self.targets, self.locked)])
                except Exception as error:
                    logging.error("Debug session stopped: %s", error)
                    try:
                        self.actuator.release("debug-board")
                    except Exception:
                        logging.exception("Could not release the debug session")
                    finally:
                        self.active = False
                        self.stopping = False
                        self.session = None
                        self.exit = 1
                        self.result = str(error)

    def home_worker(self):
        try:
            result, error = run_homing(self.actuator, self.mocap, self.cancel, self.runs)
        except Exception as failure:
            self.actuator.release("debug-board")
            result, error = "failed", str(failure)
        self.finished.put((result, error))

    def handle(self, action, values):
        with self.state_lock:
            return self.handle_locked(action, values)

    def handle_locked(self, action, values):
        if action == "start":
            tool = values["tool"]
            if tool not in ("continuous", "pid", "jog", "homing"):
                raise ValueError("The twin supports PID Multi, Continuous interaction, Visual winding and Homing.")
            if self.active:
                raise RuntimeError("Another debug session is active")
            max_force = (min(self.actuator.calibration.max_force_kgf, SOFT_LIMIT_KGF + BACKOFF_MARGIN_KGF)
                         if tool == "homing" else None)
            self.actuator.acquire("debug-board", manual=tool == "jog",
                                  uncapped_steps=tool in ("continuous", "pid", "jog"),
                                  max_force=max_force, max_rate=self.jog_rate if tool == "jog" else None)
            self.session = secrets.token_hex(12)
            self.tool = tool
            self.active = True
            self.stopping = False
            self.exit = self.result = None
            self.jog_pending = None
            self.targets = [0.1 if tool == "pid" else 0.0] * 6
            self.locked = [True] * 6
            self.controls = ContinuousTargets()
            self.controls.locked = self.locked
            self.start_steps = [row[1] for row in self.actuator.status()]
            if tool == "homing":
                self.cancel.clear()
                self.home_thread = threading.Thread(target=self.home_worker, name="twin-homing", daemon=True)
                self.home_thread.start()
        elif action == "stop" and self.active:
            if self.tool == "homing":
                self.stopping = True
                self.cancel.set()
            else:
                self.actuator.release("debug-board")
                self.active = False
                self.jog_pending = None
                self.session = self.tool = None
                self.exit = 0
        elif action == "control":
            if not self.active or self.stopping or values["session"] != self.session:
                raise RuntimeError("Control session ended")
            motor = int(values["motor"])
            if not 0 <= motor < 6:
                raise ValueError("Invalid motor")
            if "locked" in values and self.tool in ("pid", "continuous"):
                if values["locked"] not in ("true", "false"):
                    raise ValueError("Invalid PID lock")
                self.locked[motor] = values["locked"] == "true"
            elif self.tool == "continuous":
                self.controls.apply(self.targets, self.limit, [parse_continuous(values, self.limit)])
            elif self.tool == "pid":
                target = float(values["target"])
                if not 0 <= target <= min(5, self.limit):
                    raise ValueError("Force target exceeds the model limit")
                self.targets[motor] = target
            elif self.tool == "jog":
                direction = int(values["direction"])
                if direction not in (-1, 0, 1):
                    raise ValueError("Invalid jog direction")
                target = self.actuator.jog("debug-board", motor, direction, TAP_STEPS, self.jog_rate)
                self.jog_pending = (motor, direction, target, time.monotonic() + 0.1) if direction else None
            else:
                raise ValueError("Homing does not accept manual commands")
        with self.shared.lock:
            loads = self.shared.measured_kgf.tolist()
        telemetry = {}
        if self.active and self.tool in ("pid", "continuous"):
            telemetry = dict(targets=self.targets.copy(), loads=loads, locked=self.locked.copy(),
                             minimum=self.controls.minimum, maximum=self.controls.maximum,
                             decay=self.controls.decay)
        elif self.active and self.tool == "jog":
            telemetry = dict(steps=[row[1] - start for row, start in zip(self.actuator.status(), self.start_steps)])
        available = self.actuator.supported and (self.actuator.owner in (None, "debug-board"))
        return dict(twin=True, tools=["pid", "continuous", "jog", "homing"] if available else [],
                    motors=[0, 1, 4, 5, 3, 2], session=self.session,
                    running=self.active, stopping=self.stopping, tool=self.tool, exit=self.exit,
                    result=self.result, telemetry=telemetry, posture=posture(self.mocap))

    def close(self):
        self.cancel.set()
        self.refresh_stop.set()
        self.refresh_thread.join(timeout=3)
        if self.home_thread:
            self.home_thread.join(timeout=3)
        with self.state_lock:
            self.actuator.release("debug-board")
