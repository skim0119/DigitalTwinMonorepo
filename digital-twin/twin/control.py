"""Use the real force controller with in-process synthetic sensor samples."""
import fcntl
import os
import socket
import struct
import sys
import threading
import time

import numpy as np
from experiment_runner.hardware import Calibration
from experiment_runner.server import HARDWARE_LOCK
from instrumentation import LoadCells
from spirob.data import NEWTONS_PER_KGF
from spirob.geometry import MAX_TENDON_FORCE_N

from control_core import _open_controller


class Shared:
    def __init__(self):
        self.lock = threading.RLock()
        self.true_kgf = np.zeros(6)
        self.measured_kgf = np.zeros(6)
        self.steps = np.zeros(6)
        self.rate = np.zeros(6)
        self.targets = [None] * 6
        self.sensor_time = 0.0
        self.owner = None
        self.realtime_factor = None
        self.fault = None


class Feedback:
    """Publish loads directly to control_core; no GPIO streamer is started."""

    def __init__(self, shared, settings, seed, port=5050):
        self.shared = shared
        self.cells = LoadCells(settings, seed)
        self.port = port
        self.stop_event = threading.Event()
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        name = f"spirob-hx711-v2-{os.geteuid()}-{port}"
        self.address = "\0" + name if sys.platform == "linux" else "/tmp/" + name + ".sock"
        self.socket.bind(self.address)
        self.socket.listen(1)
        self.socket.settimeout(0.01)
        self.thread = threading.Thread(target=self.run, name="virtual-load-cells", daemon=True)
        self.thread.start()

    def run(self):
        connection = None
        interval = self.cells.interval
        tick = time.monotonic()
        clock = time.CLOCK_MONOTONIC_RAW if sys.platform == "darwin" else time.CLOCK_MONOTONIC
        while not self.stop_event.is_set():
            if connection is None:
                try:
                    connection, _ = self.socket.accept()
                    connection.settimeout(0.1)
                except socket.timeout:
                    pass
                except OSError:
                    break
            now = time.monotonic()
            if now < tick:
                self.stop_event.wait(tick - now)
                continue
            with self.shared.lock:
                true = self.shared.true_kgf.copy()
            measured = self.cells.sample(now, true)
            with self.shared.lock:
                self.shared.measured_kgf = measured
                self.shared.sensor_time = now
            if connection is not None:
                stamp = time.clock_gettime_ns(clock)
                try:
                    connection.sendall(b"".join(struct.pack("=QqddQ", i, stamp, float(value), float(value), 0)
                                                for i, value in enumerate(measured)))
                except OSError:
                    connection.close()
                    connection = None
            tick = max(tick + interval, now + interval * 0.1)
        if connection is not None:
            connection.close()

    def close(self):
        self.stop_event.set()
        self.socket.close()
        self.thread.join(timeout=2)
        if sys.platform != "linux":
            try:
                os.unlink(self.address)
            except FileNotFoundError:
                pass


class Actuator:
    interval = 0.025

    def __init__(self, shared, pins, feedback, *, supported=True):
        self.shared = shared
        self.pins = pins
        self.feedback = feedback
        self.calibration = Calibration.force_only(pins)
        self.lock = threading.RLock()
        self.controller = None
        self.origin = np.zeros(6, dtype=int)
        self.owner = None
        self.lease = None
        self.supported = supported
        self.study = None

    def validate(self, table):
        if self.study:
            raise ValueError("Exit the study in the twin viewer first.")
        if self.shared.fault:
            raise ValueError(f"Simulation fault: {self.shared.fault}. Reset the arm in the viewer.")
        if not self.supported:
            raise ValueError("Experiment playback requires a model with six tendons.")
        self.calibration.validate(table)
        maximum = MAX_TENDON_FORCE_N / (NEWTONS_PER_KGF if table.unit == "kgf" else 1)
        for index, row in enumerate(table.values):
            if any(value is not None and value > maximum for value in row):
                prefix = f"Row {table.rows[index]}: " if table.rows else ""
                raise ValueError(prefix + f"The selected simulator supports at most {maximum:.3f} {table.unit} per tendon.")

    def acquire(self, owner, *, manual=False, uncapped_steps=False, max_force=None, max_rate=None):
        with self.lock:
            if self.study:
                raise RuntimeError("Exit the study in the twin viewer first.")
            if self.shared.fault:
                raise RuntimeError(f"Simulation fault: {self.shared.fault}. Reset the arm in the viewer.")
            if not self.supported:
                raise RuntimeError("This control requires a model with six tendons")
            if self.owner is not None:
                raise RuntimeError(f"Motors are in use by {self.owner}")
            if owner != "experiment":
                self.lease = HARDWARE_LOCK.open("a")
                try:
                    fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    self.lease.close()
                    self.lease = None
                    raise RuntimeError("Motors are in use by an experiment") from None
            self.owner = owner
            with self.shared.lock:
                self.shared.owner = owner
            try:
                limit = 0 if uncapped_steps else self.calibration.step_limit
                bounds = None
                if limit:
                    # After uncapped travel, allow travel back from outside the range.
                    bounds = [(min(0, -limit - int(p)), max(0, limit - int(p)))
                              for p in self.origin]
                self.controller = _open_controller(
                    self.pins, bounds, port_stream_gpio=self.feedback.port,
                    max_tightening_steps=limit, simulate=True, manual_motion=manual,
                    max_force=max_force, max_rate=max_rate,
                )
                deadline = time.monotonic() + 3
                while not self.controller.ready():
                    if time.monotonic() > deadline:
                        raise RuntimeError("Virtual load cells did not become ready")
                    time.sleep(0.01)
            except Exception:
                if self.controller is not None:
                    self.controller.stop()
                    self.controller = None
                self.owner = None
                with self.shared.lock:
                    self.shared.owner = None
                if self.lease:
                    self.lease.close()
                    self.lease = None
                raise

    def command(self, owner, targets, *, timeout_s=0.35):
        with self.lock:
            if self.shared.fault:
                raise RuntimeError(f"Simulation fault: {self.shared.fault}")
            if self.owner != owner or self.controller is None:
                raise RuntimeError("Motor session ended")
            self.controller.command(list(targets), command_timeout_s=timeout_s)
            with self.shared.lock:
                self.shared.targets = list(targets)

    def jog(self, owner, motor, direction, steps, rate, *, target=None):
        with self.lock:
            if self.shared.fault:
                raise RuntimeError(f"Simulation fault: {self.shared.fault}")
            if self.owner != owner or self.controller is None:
                raise RuntimeError("Motor session ended")
            current = self.controller.status()[motor][1] + int(self.origin[motor])
            target = (current + direction * steps if target is None else target) if direction else None
            relative = None if target is None else target - int(self.origin[motor])
            self.controller.manual_command(motor, direction * rate, relative)
            return target

    def home_ready(self, owner):
        with self.lock:
            if self.shared.fault:
                raise RuntimeError(f"Simulation fault: {self.shared.fault}")
            if self.owner != owner or self.controller is None:
                raise RuntimeError("Motor session ended")
            return self.controller.ready()

    def home_pid_status(self, owner):
        with self.lock:
            if self.owner != owner or self.controller is None:
                raise RuntimeError("Motor session ended")
            return self.controller.pid_status()

    def status(self):
        with self.lock:
            if self.controller is None:
                return [(float(self.shared.measured_kgf[i]), int(self.origin[i]), 0.0)
                        for i in range(6)]
            status = self.controller.status()
            return [(float(force), int(steps + self.origin[i]), float(rate))
                    for i, (force, steps, rate) in enumerate(status)]

    def release(self, owner):
        with self.lock:
            if self.owner != owner:
                return
            controller, self.controller = self.controller, None
            if controller:
                controller.stop()
                self.origin += np.asarray([x[1] for x in controller.status()], dtype=int)
            self.owner = None
            if self.lease:
                self.lease.close()
                self.lease = None
            with self.shared.lock:
                self.shared.owner = None
                self.shared.targets = [None] * 6

    def open(self, table, cancel):
        self.validate(table)
        if not cancel.is_set():
            self.acquire("experiment")

    def update(self, table, values, _now, _dt, end):
        if time.monotonic() >= end:
            return None
        scale = NEWTONS_PER_KGF if table.unit == "N" else 1
        self.command("experiment", [None if x is None else x / scale for x in values])
        return self.status()

    def finish(self):
        self.release("experiment")

    close = finish
