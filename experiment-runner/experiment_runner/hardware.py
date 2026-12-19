"""Adapt experiment tables to the native Pi controller."""
import math
import os
import time
from dataclasses import dataclass

GRAVITY = 9.80665


@dataclass(frozen=True)
class Calibration:
    steps_per_mm: tuple
    travel_mm: tuple
    max_force_kgf: float
    max_step_rate: float
    step_limit: int | None = None

    @classmethod
    def load(cls, config, limits):
        scales = tuple(float(value) for value in config["steps_per_mm"])
        travel = tuple(tuple(map(float, bounds)) for bounds in config["travel_mm"])
        force_limit, rate_limit = limits
        force = float(config.get("max_force_kgf", force_limit))
        rate = float(config.get("max_step_rate", rate_limit))
        if len(scales) != 6 or not all(math.isfinite(x) and x != 0 for x in scales):
            raise ValueError("Supply six signed, nonzero steps_per_mm calibrations.")
        if len(travel) != 6 or any(len(x) != 2 or not all(map(math.isfinite, x))
                                    or not x[0] <= 0 <= x[1] or x[0] == x[1] for x in travel):
            raise ValueError("Supply six finite travel ranges that contain zero.")
        if not (0 < force <= force_limit and 0 < rate <= rate_limit):
            raise ValueError("Calibration limits must be positive and within the global force and step-rate limits.")
        for scale, bounds in zip(scales, travel):
            low, high = sorted(value * scale for value in bounds)
            if not -2**31 <= low < high < 2**31 or math.ceil(low) >= math.floor(high):
                raise ValueError("Each calibrated range must cover at least one full motor step.")
        return cls(scales, travel, force, rate)

    @classmethod
    def force_only(cls, settings):
        steps = settings.get("max_tightening_steps")
        if type(steps) is not int or not 0 < steps < 2**31:
            raise ValueError("Force-only mode requires a positive max_tightening_steps in pins.json.")
        return cls((), (), float(settings["max_force_kgf"]),
                   float(settings["max_step_rate"]), step_limit=steps)

    def validate(self, table):
        if table.mode != "force":
            raise ValueError("Live hardware supports force tables only.")
        scale = GRAVITY if table.unit == "N" else 1
        for index, row in enumerate(table.values):
            if any(value is not None and value / scale >= self.max_force_kgf for value in row):
                prefix = f"Row {table.rows[index]}: " if table.rows else ""
                raise ValueError(prefix + "A force command meets or exceeds the configured tension limit.")


class Hardware:
    """Bridge validated physical units to the native control worker."""

    interval = 0.025

    def __init__(self, calibration, *, open_controller=None):
        self.calibration = calibration
        self.open_controller = open_controller
        self.controller = None
        self.position_steps = (0,) * 6

    def validate(self, table):
        self.calibration.validate(table)

    def open(self, table, cancel):
        self.validate(table)
        self.open_at_position(cancel)

    def open_at_position(self, cancel):
        if self.open_controller is None:
            from control_core import _open_trial_controller as open_controller
            self.open_controller = open_controller
        config = self.calibration
        if config.step_limit is not None:
            limit = config.step_limit
            self.bounds = [(-limit - position, limit - position) for position in self.position_steps]
        else:
            self.bounds = []
            for travel, scale, position in zip(config.travel_mm, config.steps_per_mm, self.position_steps):
                low, high = sorted(x * scale for x in travel)
                self.bounds.append((math.ceil(low) - position, math.floor(high) - position))
        self.controller = self.open_controller(
            step_bounds=self.bounds,
            port_stream_gpio=int(os.environ.get("SPIROB_MONITOR_PORT", "5050")),
            max_force=config.max_force_kgf, max_rate=config.max_step_rate,
            max_tightening_steps=config.step_limit or 0,
        )
        self.wait_ready(cancel)

    def wait_ready(self, cancel):
        deadline = time.monotonic() + 3
        while not cancel.is_set() and not self.controller.ready():
            if time.monotonic() >= deadline:
                raise RuntimeError("No fresh HX711 readings. Start the updated GPIO streamer.")
            cancel.wait(0.025)

    def update(self, table, values, _now, _dt, end):
        targets = [None if x is None else x / (GRAVITY if table.unit == "N" else 1)
                   for x in values]
        remaining = end - time.monotonic()
        if remaining <= 0:
            return None
        self.controller.command(targets, command_timeout_s=min(0.35, remaining))
        return [(force, steps + origin, speed) for (force, steps, speed), origin
                in zip(self.controller.status(), self.position_steps)]

    def finish(self):
        if self.controller:
            controller, self.controller = self.controller, None
            controller.stop()
            self.position_steps = tuple(
                origin + steps for origin, (_, steps, _) in zip(self.position_steps, controller.status())
            )

    close = finish
