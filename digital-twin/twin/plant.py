"""Connect motor positions to the numeric model and emit synthetic mocap."""
from collections import deque
import heapq
import math
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np

from rotations import product, rotate, rotation_exp
from spirob.data import NEWTONS_PER_KGF
from spirob.geometry import MAX_TENDON_FORCE_N


class Plant:
    def __init__(self, robot, shared, settings, motor_mapping):
        self.robot, self.shared, self.settings = robot, shared, settings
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

    def advance(self, now, status):
        positions = np.asarray([row[1] for row in status], dtype=float)
        rates = np.asarray([row[2] for row in status], dtype=float)
        self.commands.append((now, positions))
        cutoff = now - self.settings["command_delay_s"]
        while self.commands and self.commands[0][0] <= cutoff:
            _, delayed = self.commands.popleft()
            movement = delayed - self.last_steps
            direction = np.sign(movement)
            changed = (direction != 0) & (self.direction != 0) & (direction != self.direction)
            self.backlash_left[changed] = self.settings["backlash_steps"]
            used = np.minimum(np.abs(movement), self.backlash_left)
            self.backlash_left -= used
            self.effective_steps += direction * (np.abs(movement) - used)
            self.direction = np.where(direction != 0, direction, self.direction)
            self.last_steps = delayed
        motor_position = self.effective_steps[self.motor_mapping]
        if hasattr(self.robot, "cables"):
            pull_mm = np.clip(motor_position / self.settings["steps_per_mm"], 0, self.robot.max_pull * 1000)
            self.robot.applied_tensions = pull_mm
            self.robot.advance_frame()
            model_load = self.robot.tension.numpy() / NEWTONS_PER_KGF
        else:
            model_load = np.clip(motor_position * self.settings["force_kgf_per_step"],
                                 0, MAX_TENDON_FORCE_N / NEWTONS_PER_KGF)
            self.robot.applied_tensions = model_load * NEWTONS_PER_KGF
            self.robot.advance_frame()
        if not np.isfinite(model_load).all():
            raise RuntimeError("The numeric model produced a non-finite tendon load")
        loads = np.empty(6)
        loads[self.motor_mapping] = model_load
        with self.shared.lock:
            self.shared.true_kgf = loads
            self.shared.steps = positions
            self.shared.rate = rates


class Mocap:
    def __init__(self, robot, runner, settings, seed):
        self.robot, self.runner, self.settings = robot, runner, settings
        self.random = np.random.default_rng(seed)
        self.pending = []
        self.sequence = 0
        self.next_sample = 0.0
        self.latest = {}
        self.latest_received_s = 0.0
        self.latest_lock = threading.Lock()
        self.frame_q = np.asarray(settings["rotation_xyzw"], dtype=float)
        self.frame_q /= np.linalg.norm(self.frame_q)
        self.translation = np.asarray(settings["translation_m"], dtype=float)
        for name, index in settings["markers"].items():
            if not -robot.n <= index < robot.n:
                raise ValueError(f"Marker {name} link index is outside the model")

    def capture(self, now):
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
                point = pose[:3] + rotate(pose[3:], np.array([0, 0, self.robot.link_half_lengths[index]]))
            point = rotate(self.frame_q, point) + self.translation
            point += self.random.normal(0, self.settings["position_noise_std_m"], 3)
            orientation = product(self.frame_q, pose[3:])
            noise = np.deg2rad(self.settings["orientation_noise_std_deg"])
            orientation = product(rotation_exp(self.random.normal(0, noise, 3)), orientation)
            orientation /= np.linalg.norm(orientation)
            output[name] = [*map(float, point), *map(float, orientation)]
        latency = max(0, self.settings["latency_s"] +
                      self.random.normal(0, self.settings["jitter_std_s"]))
        self.sequence += 1
        heapq.heappush(self.pending, (now + latency, self.sequence, time.time_ns(), output))

    @staticmethod
    def cloud(stamp, frame, points):
        fields = [SimpleNamespace(name=name, offset=i * 4, datatype=7, count=1)
                  for i, name in enumerate("xyz")]
        data = b"".join(struct.pack("<fff", *point) for point in points)
        header = SimpleNamespace(stamp=SimpleNamespace(sec=stamp // 1_000_000_000,
                                                       nanosec=stamp % 1_000_000_000),
                                 frame_id=frame)
        return SimpleNamespace(width=len(points), height=1, fields=fields, is_bigendian=False,
                               point_step=12, row_step=len(data), data=data, header=header)

    def update(self, now):
        if now >= self.next_sample:
            self.capture(now)
            self.next_sample = max(self.next_sample + 1 / self.settings["rate_hz"], now)
        while self.pending and self.pending[0][0] <= now:
            _, _, stamp, poses = heapq.heappop(self.pending)
            with self.latest_lock:
                self.latest = poses
                self.latest_received_s = time.monotonic()
            if poses:
                self.runner.on_point_cloud(self.cloud(stamp, self.settings["frame"],
                                                       [p[:3] for p in poses.values()]))
                received = time.monotonic()
                for name, pose in poses.items():
                    self.runner.on_pose(received, stamp, self.settings["frame"], name, pose)
                self.runner.mocap_ready.set()

    def snapshot(self):
        with self.latest_lock:
            return self.latest_received_s, self.latest.copy()
