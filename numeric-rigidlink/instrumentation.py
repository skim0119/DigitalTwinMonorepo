"""Arm response and virtual instrumentation shared by live and batch runs."""

import heapq
from collections import deque

import numpy as np
from rotations import product, rotate, rotation_exp
from spirob.data import NEWTONS_PER_KGF
from spirob.geometry import MAX_TENDON_FORCE_N


def tendon_response(robot):
    """Return tendon loads (N) and commanded or estimated shortening (mm)."""
    if hasattr(robot, "cables"):
        tension = robot.tension.numpy().copy()
        pull_mm = robot.applied_tensions.copy()
    else:
        if hasattr(robot, "bend_angles"):
            angles = robot.bend_angles()
        else:
            import newton

            newton.eval_ik(robot.model, robot.state_0, robot.plot_q, robot.plot_qd)
            angles = robot.plot_q.numpy()[robot.q_indices].reshape(-1, 2)
        radii = 0.4 * (robot.radii[:-1] + robot.radii[1:])
        x_bend, y_bend = np.sum(angles * radii[:, None], axis=0)
        pull_mm = 1000.0 * (
            np.sin(robot.tendon_angles) * x_bend - np.cos(robot.tendon_angles) * y_bend
        )
        tension = robot.applied_tensions.copy()
    return tension, pull_mm


class LoadCells:
    def __init__(self, settings, seed):
        self.settings = settings
        self.random = np.random.default_rng(seed)
        self.history = deque()
        self.interval = 1 / settings["rate_hz"]

    def sample(self, now, true):
        history = self.history
        history.append((now, true.copy()))
        cutoff = now - self.settings["latency_s"]
        while len(history) > 1 and history[1][0] <= cutoff:
            history.popleft()
        delayed = history[0][1] if history[0][0] <= cutoff else np.zeros(6)
        return (
            delayed
            + np.asarray(self.settings["bias_kgf"])
            + self.random.normal(0, self.settings["noise_std_kgf"], 6)
        )


class Plant:
    def __init__(self, robot, settings, motor_mapping):
        self.robot, self.settings = robot, settings
        self.motor_mapping = list(motor_mapping)
        self.commands = deque()
        self.last_steps = np.zeros(6)
        self.effective_steps = np.zeros(6)
        self.direction = np.zeros(6)
        self.backlash_left = np.zeros(6)

    def reset(self):
        self.commands.clear()
        self.last_steps.fill(0)
        self.effective_steps.fill(0)
        self.direction.fill(0)
        self.backlash_left.fill(0)

    def advance(self, now, positions):
        positions = np.asarray(positions, dtype=float)
        if positions.shape != (6,) or not np.isfinite(positions).all():
            raise ValueError("Expected six finite motor positions")
        self.commands.append((now, positions.copy()))
        cutoff = now - self.settings["command_delay_s"]
        while self.commands and self.commands[0][0] <= cutoff:
            _, delayed = self.commands.popleft()
            movement = delayed - self.last_steps
            direction = np.sign(movement)
            changed = (
                (direction != 0) & (self.direction != 0) & (direction != self.direction)
            )
            self.backlash_left[changed] = self.settings["backlash_steps"]
            used = np.minimum(np.abs(movement), self.backlash_left)
            self.backlash_left -= used
            self.effective_steps += direction * (np.abs(movement) - used)
            self.direction = np.where(direction != 0, direction, self.direction)
            self.last_steps = delayed
        motor_position = self.effective_steps[self.motor_mapping]
        if hasattr(self.robot, "cables"):
            pull_mm = np.clip(
                motor_position / self.settings["steps_per_mm"],
                0,
                self.robot.max_pull * 1000,
            )
            self.robot.applied_tensions = pull_mm
            self.robot.advance_frame()
            model_load = self.robot.tension.numpy() / NEWTONS_PER_KGF
        else:
            model_load = np.clip(
                motor_position * self.settings["force_kgf_per_step"],
                0,
                MAX_TENDON_FORCE_N / NEWTONS_PER_KGF,
            )
            self.robot.applied_tensions = model_load * NEWTONS_PER_KGF
            self.robot.advance_frame()
        if not np.isfinite(model_load).all():
            raise RuntimeError("The numeric model produced a non-finite tendon load")
        loads = np.empty(6)
        loads[self.motor_mapping] = model_load
        return loads


class Mocap:
    def __init__(self, robot, settings, seed):
        self.robot, self.settings = robot, settings
        self.random = np.random.default_rng(seed)
        self.pending = []
        self.sequence = 0
        self.next_sample = 0.0
        self.latest = {}
        self.frame_q = np.asarray(settings["rotation_xyzw"], dtype=float)
        self.frame_q /= np.linalg.norm(self.frame_q)
        self.translation = np.asarray(settings["translation_m"], dtype=float)
        for name, index in settings["markers"].items():
            if not -robot.n <= index < robot.n:
                raise ValueError(f"Marker {name} link index is outside the model")

    def capture(self, now, stamp):
        poses = self.robot.state_0.body_q.numpy()[self.robot.body_indices]
        if not np.isfinite(poses).all():
            raise RuntimeError("The numeric model produced a non-finite arm pose")
        endpoints = self.robot.link_endpoints(poses)
        output = {}
        for name, index in self.settings["markers"].items():
            if self.random.random() < self.settings["dropout_probability"]:
                continue
            pose = poses[index]
            point = endpoints[index]
            if name == "arm_base":
                point = pose[:3] + rotate(
                    pose[3:], np.array([0, 0, self.robot.link_half_lengths[index]])
                )
            point = rotate(self.frame_q, point) + self.translation
            point += self.random.normal(0, self.settings["position_noise_std_m"], 3)
            orientation = product(self.frame_q, pose[3:])
            noise = np.deg2rad(self.settings["orientation_noise_std_deg"])
            orientation = product(
                rotation_exp(self.random.normal(0, noise, 3)), orientation
            )
            orientation /= np.linalg.norm(orientation)
            output[name] = [*map(float, point), *map(float, orientation)]
        latency = max(
            0,
            self.settings["latency_s"]
            + self.random.normal(0, self.settings["jitter_std_s"]),
        )
        self.sequence += 1
        heapq.heappush(self.pending, (now + latency, self.sequence, stamp, output))

    def update(self, now, stamp=None):
        if now >= self.next_sample:
            self.capture(now, stamp if stamp is not None else round(now * 1e9))
            self.next_sample = max(self.next_sample + 1 / self.settings["rate_hz"], now)
        delivered = []
        while self.pending and self.pending[0][0] <= now:
            _, _, timestamp, self.latest = heapq.heappop(self.pending)
            delivered.append((timestamp, self.latest))
        return delivered
