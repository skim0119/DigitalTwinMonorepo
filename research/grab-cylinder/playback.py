"""Shared timed force-table executor. The auxiliary stream is deliberately absent."""

from collections import deque
import time

import numpy as np

import rig


class Halt(RuntimeError):
    """Operator, telemetry or controller stop. Do not issue further commands."""


def fixed_profile(job):
    """Only reviewed, open-loop point profiles can run without pose data."""
    return rig.reviewed_point(job) and job.get("feedback") is None


class Playback:
    settle_timeout_s = 15

    def configure(self, job):
        self.table = rig.validate(job)
        self.tracker = None
        self.read_tip = None
        if isinstance(job.get("feedback"), dict):
            from tip_feedback import Tracker

            if not rig.reviewed_point(job):
                raise ValueError("Tip tracking requires a reviewed point profile")
            self.tracker = Tracker(job["feedback"], len(self.table), job["trials"][0],
                                   job["config"]["target_limit_kgf"])
        self.reviewed = rig.reviewed_point(job)
        self.needs_pose = not fixed_profile(job)

    def __init__(self, job, controller, read_pose, action, clock=time):
        self.configure(job)
        self.job = job
        self.cfg = job["config"]
        self.clock = clock
        self.controller = controller
        self.read_pose = read_pose
        self.action = action
        self.cap = rig.pins()["max_tightening_steps"]
        self.log = []
        self.events = []
        self.completed = []
        self.target = np.full(6, rig.PRELOAD)
        self.last = None
        self.deadline = None
        self.stationary = deque()
        self.final_status = None
        self.trial = None
        self.phase = None
        self.progress = None

    def event(self, phase):
        if self.phase != phase:
            self.events.append(
                dict(
                    monotonic_ns=self.clock.monotonic_ns(),
                    trial=self.trial,
                    phase=phase,
                )
            )
            self.phase = phase
            if self.progress and phase != "controller_stopped":
                self.progress(self)

    def check(self, opening=False):
        if not self.controller.ready():
            raise Halt("Controller lost fresh load readings")
        status = self.controller.status()
        loads, steps, rates = np.asarray(status, dtype=float).T
        counts = [self.controller.tightening_steps(i) for i in range(6)]
        self.final_status = status
        # Keep signed readings in the log. The native PID treats negative
        # readings as zero tension when computing the control error.
        if (
            len(loads) != 6
            or not np.isfinite(status).all()
            # Point trials use the native controller's measured-force trip.
            or (self.job["schema"] != rig.POINT_PID and loads.max() >= self.cfg["trip_kgf"])
            or abs(steps).max() >= self.cap
            or max(counts) >= self.cap
        ):
            raise Halt("Invalid feedback, force trip or travel limit")
        # Fixed profiles use load feedback from inspection through release.
        xyz = None
        if self.needs_pose and not (self.tracker and self.trial is not None):
            pose = self.read_pose()
            if not self.reviewed:
                rig.consistent(pose, self.job["geometry"], opening=opening)
            xyz = np.array(list(pose["markers_mm"].values()))
        now = self.clock.monotonic_ns()
        settled = self.loads_settled(loads)
        self.stationary.append((now, settled, xyz))
        while self.stationary and self.stationary[0][0] < now - 350_000_000:
            self.stationary.popleft()
        return status, counts

    def loads_settled(self, loads):
        return bool(np.all(abs(loads - rig.PRELOAD) <= 0.03))

    def stable(self):
        return (
            len(self.stationary) > 1
            and self.stationary[-1][0] - self.stationary[0][0] >= 250_000_000
            and all(
                ok and (p is None or np.linalg.norm(p - self.stationary[-1][2], axis=1).max() < 4)
                for _, ok, p in self.stationary
            )
        )

    def preflight(self):
        self.event("preflight")
        deadline = self.clock.monotonic_ns() + 5_000_000_000
        while self.clock.monotonic_ns() < deadline:
            if self.action():
                raise Halt("Stopped before first command")
            if self.controller.ready():
                self.check(opening=True)
                if self.stable():
                    return
            else:
                self.stationary.clear()
            self.clock.sleep(0.02)
        message = "Need fresh, stable 0.10 ± 0.03 kgf on every tendon"
        raise Halt(message + (" and stationary markers" if self.needs_pose else ""))

    def tick(self, row, rate, sample, *, feedback=None, reviewed=False):
        status, counts = self.check() if feedback is None else feedback
        now = self.clock.monotonic_ns()
        if self.last is not None:
            elapsed = (now - self.last) * 1e-9
            limit_ms = 250 if self.reviewed else 100
            if elapsed > limit_ms / 1000:
                raise Halt(f"Force loop delayed over {limit_ms} ms")
            if not reviewed and np.max(abs(row - self.target)) > self.cfg["slew_kgf_s"] * elapsed + 1e-6:
                raise Halt("Force ramp exceeds configured slew")
        self.controller.command(
            row.tolist(), command_timeout_s=0.25 if self.reviewed else 0.2,
            target_rates=rate.tolist()
        )
        self.target = row
        self.last = now
        loads, steps, rates = zip(*status)
        self.log.append(
            dict(
                monotonic_ns=now,
                trial=self.trial,
                phase=self.phase,
                sample=sample,
                target_kgf=row.tolist(),
                target_rate_kgf_s=rate.tolist(),
                measured_kgf=loads,
                motor_steps=steps,
                step_rate=rates,
                tightening_steps=counts,
            )
        )

    def wait_tick(self):
        if self.last is not None:
            # Anchor the cadence to the session clock, so scheduler jitter
            # and processing time do not accumulate across a long recording.
            period = round(1e9 / rig.RATE)
            if self.deadline is None or self.deadline + period // 2 < self.last:
                self.deadline = self.last
            self.deadline += period
            delay = (self.deadline - self.clock.monotonic_ns()) * 1e-9
            if delay > 0:
                self.clock.sleep(delay)
        action = self.action()
        if action == "stop":
            raise Halt("Stop requested or operator connection lost")
        return action

    def settle(self, release=False):
        self.event("settle")
        deadline = self.clock.monotonic_ns() + self.settle_timeout_s * 1_000_000_000
        while not self.stable():
            if self.clock.monotonic_ns() > deadline:
                raise Halt("Could not verify preload and rest after release")
            if self.wait_tick() == "release" and not release:
                return False
            self.tick(np.full(6, rig.PRELOAD), np.zeros(6), None)
        return True

    def relax(self):
        self.event("operator_release")
        slope = self.cfg["slew_kgf_s"]
        while (self.target != rig.PRELOAD).any():
            self.wait_tick()
            dt = min(1 / rig.RATE, (self.clock.monotonic_ns() - self.last) * 1e-9)
            row = np.clip(rig.PRELOAD, self.target - slope * dt, self.target + slope * dt)
            self.tick(row, (row - self.target) / dt, None)
        self.settle(release=True)
        self.event("released")

    def inspect_preload(self):
        """Read-only check of whether preload can be settled before preflight."""
        self.event("inspect")
        end = self.clock.monotonic_ns() + 5_000_000_000
        while self.clock.monotonic_ns() < end:
            if self.wait_tick():
                raise Halt("Preload interrupted")
            if not self.controller.ready():
                self.stationary.clear()
                self.clock.sleep(0.02)
                continue
            status, _ = self.check(opening=True)
            loads = np.asarray(status)[:, 0]
            if (
                len(self.stationary) < 2
                or self.stationary[-1][0] - self.stationary[0][0] < 250_000_000
            ):
                self.clock.sleep(0.02)
                continue
            if self.needs_pose and any(
                np.linalg.norm(p - self.stationary[-1][2], axis=1).max() >= 4
                for _, _, p in self.stationary
            ):
                raise Halt("Arm moving before preload")
            return loads
        raise Halt("No stable readings for preload")

    def trim_preload(self):
        """Ramp to preload before the normal preflight."""
        loads = self.inspect_preload()
        if self.stable():
            return
        self.event("preload")
        # Preserve signed telemetry without commanding negative tension or
        # copying a sensor reading above the configured command ceiling.
        self.target = np.clip(loads, 0, self.cfg["target_limit_kgf"])
        end = self.clock.monotonic_ns() + 5_000_000_000
        while self.clock.monotonic_ns() < end:
            if self.wait_tick():
                raise Halt("Preload interrupted")
            feedback = self.check(opening=True)
            step = min(self.cfg["slew_kgf_s"], 0.15) / rig.RATE
            delta = np.clip(rig.PRELOAD - self.target, -step, step)
            self.tick(self.target + delta, delta * rig.RATE, None, feedback=feedback)
            if np.allclose(self.target, rig.PRELOAD) and self.stable():
                return
        raise Halt("Preload adjustment timed out")

    def play(self):
        if self.cfg.get("trim_preload") is True:
            self.trim_preload()
        self.preflight()
        # Each sample uses monotonic elapsed time. Never catch up after a stall.
        for t in self.job["trials"]:
            self.trial = t["uuid"]
            reviewed = self.reviewed
            if reviewed:
                self.stationary.clear()
            sample = float(t["start"])
            sampled_at = None
            dt = 1 / rig.RATE
            final = t["stop"] - 1
            while True:
                if self.wait_tick() == "release":
                    self.relax()
                    return "released"
                # Use fresh feedback, and measure from the same point in the
                # preceding tick. Otherwise each pose read shortens the ramp clock.
                feedback = self.check()
                now = self.clock.monotonic_ns()
                if sampled_at is not None:
                    # rig.validate already bounded every segment. For reviewed
                    # profiles advance only by time since the last command,
                    # so phase reporting delays cannot compress the next ramp.
                    dt = (now - (self.last if reviewed else sampled_at)) * 1e-9
                    if reviewed and dt > 2 / rig.RATE:
                        dt = 1 / rig.RATE
                    sample = min(final, sample + dt * rig.RATE)
                sampled_at = now
                i = int(sample)
                self.event(
                    "approach"
                    if i < t["hold"]
                    else "hold"
                    if i < t["release"]
                    else "release"
                )
                delta = self.table[min(i + 1, final)] - self.table[i]
                row = self.table[i] + (sample - i) * delta
                rate = delta * rig.RATE
                tracking = {}
                if self.tracker:
                    tip, age = self.read_tip()
                    before = self.tracker.delta.copy()
                    row, tracking = self.tracker.update(sample, row, tip, age, dt)
                    rate += (self.tracker.delta-before) / max(dt, 1e-6)
                self.tick(row, rate, sample, feedback=feedback, reviewed=reviewed)
                self.log[-1].update(tracking)
                if sample >= final:
                    break
            if not self.settle():
                self.relax()
                return "released"
            self.completed.append(self.trial)
        self.event("finished")
        return "complete"

    def execute(self):
        try:
            return self.play()
        finally:
            self.controller.stop()
            self.final_status = self.controller.status()
            self.event("controller_stopped")


def table(job, playback):
    """One record per scheduled trial, including interrupted and unstarted rows."""
    for t in job["trials"]:
        events = {
            e["phase"]: e["monotonic_ns"]
            for e in playback.events
            if e["trial"] == t["uuid"]
        }
        yield dict(
            session=job["session"],
            setup=job["setup"],
            uuid=t["uuid"],
            goal_id=t["goal_id"],
            repetition=t["repetition"],
            goal=t["goal"],
            predicted=t.get("prediction") or {},
            status="completed"
            if t["uuid"] in playback.completed
            else "partial"
            if events
            else "unstarted",
            events_ns=events,
            grasp_outcome=None,
        )
