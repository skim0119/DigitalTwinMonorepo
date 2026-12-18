"""A persistent Newton world per (candidate, independent recording)."""

import math

import newton
import numpy as np
import warp as wp

from simulation import build_simulation
from spirob.materials.warp_joint import History


@wp.kernel
def initialize(q: wp.array(dtype=float), history: wp.array(dtype=History)):
    i = wp.tid()
    h = history[i]
    h.reference = wp.vec3(q[3 * i], q[3 * i + 1], q[3 * i + 2])
    history[i] = h


@wp.kernel
def command(
    clock: wp.array(dtype=int),
    dt: float,
    offsets: wp.array(dtype=int),
    times: wp.array(dtype=float),
    loads: wp.array2d(dtype=float),
    cursor: wp.array(dtype=int),
    force: wp.array2d(dtype=float),
):
    w = wp.tid()
    trial = w % (offsets.shape[0] - 1)
    k = cursor[w]
    end = offsets[trial + 1] - 1
    t = float(clock[0] + 1) * dt
    while k < end and times[k] < t:
        k += 1
    cursor[w] = k
    a = wp.max(k - 1, offsets[trial])
    mix = wp.clamp((t - times[a]) / wp.max(1.0e-9, times[k] - times[a]), 0.0, 1.0)
    for j in range(force.shape[1]):
        force[w, j] = (1.0 - mix) * loads[a, j] + mix * loads[k, j]


@wp.kernel
def score(
    clock: wp.array(dtype=int),
    n: int,
    offsets: wp.array(dtype=int),
    ticks: wp.array(dtype=int),
    indices: wp.array2d(dtype=int),
    mounts: wp.array2d(dtype=wp.transform),
    targets: wp.array2d(dtype=wp.transform),
    weights: wp.array2d(dtype=wp.vec2),
    radial: wp.array(dtype=int),
    starts: wp.array2d(dtype=wp.vec3),
    poses: wp.array(dtype=wp.transform),
    cursor: wp.array(dtype=int),
    loss: wp.array2d(dtype=wp.vec2d),
):
    w = wp.tid()
    trial = w % (offsets.shape[0] - 1)
    i = cursor[w]
    while i < offsets[trial + 1] and ticks[i] <= clock[0]:
        for j in range(indices.shape[1]):
            idx = indices[trial, j]
            if idx >= 0:
                pose = wp.transform_multiply(poses[w * n + idx], mounts[trial, j])
                target = targets[i, j]
                p = 1000.0 * wp.transform_get_translation(pose)
                measured = wp.transform_get_translation(target)
                if clock[0] == 0:
                    starts[w, j] = p
                delta = p - measured
                err = wp.dot(delta, delta)
                if radial[trial] != 0:
                    diff = wp.length(p - starts[w, j]) - measured[0]
                    err = diff * diff
                dq = wp.quat_inverse(
                    wp.transform_get_rotation(pose)
                ) * wp.transform_get_rotation(target)
                angle = 2.0 * wp.atan2(
                    wp.length(wp.vec3(dq[0], dq[1], dq[2])), wp.abs(dq[3])
                )
                wt = weights[i, j]
                loss[w, j] += wp.vec2d(
                    wp.float64(err * wt[0]), wp.float64(angle * angle * wt[1])
                )
        i += 1
    cursor[w] = i


@wp.kernel
def tick(clock: wp.array(dtype=int)):
    clock[0] += 1


class Batch:
    def __init__(self, cfg, trials, population):
        if cfg.get("actuation", {}).get("mode") == "routed":
            raise ValueError("Calibration requires force commands")
        self.trials = trials
        self.population = population
        self.device = wp.get_device(cfg["solver"]["device"])
        self.graph = None
        with wp.ScopedDevice(self.device):
            self.arm = build_simulation(cfg, worlds=population * len(trials))
            self.pack()

    def pack(self):
        a = self.arm
        count = len(self.trials)
        width = max(len(r["indices"]) for r in self.trials)
        offsets = np.cumsum([0] + [len(r["time"]) for r in self.trials])
        self.offsets = wp.array(offsets, dtype=int)
        self.start = wp.array(np.tile(offsets[:-1], self.population), dtype=int)
        self.cursor = wp.clone(self.start)
        self.observed = wp.clone(self.start)
        self.clock = wp.zeros(1, dtype=int)
        t = np.concatenate([r["time"] for r in self.trials])
        self.times = wp.array(t, dtype=float)
        ticks = np.rint(t / a.dt).astype(np.int32)
        self.ticks = wp.array(ticks, dtype=int)
        self.steps = int(ticks.max())
        self.loads = wp.array(
            np.concatenate([r["loads"] for r in self.trials]), dtype=float
        )
        if self.loads.shape[1] != len(a.tendon_angles):
            raise ValueError("Recording and model tendon counts differ")
        self.initial = wp.array(
            np.tile(
                np.stack([r["initial"] for r in self.trials]).ravel(), self.population
            ),
            dtype=float,
        )
        self.radial = wp.array(
            [int(r.get("radial", False)) for r in self.trials], dtype=int
        )
        ids = np.full((count, width), -1)
        mounts = np.zeros((count, width, 7))
        targets = np.zeros((len(t), width, 7))
        weights = np.zeros((len(t), width, 2))
        for j, r in enumerate(self.trials):
            ix = r["indices"]
            m = len(ix)
            ids[j, :m] = ix
            mounts[j, :m, :3] = r["offset"] * 0.001
            mounts[j, :m, 2] -= a.link_half_lengths[ix]
            mounts[j, :m, 3:] = r["mount"]
            section = slice(offsets[j], offsets[j + 1])
            targets[section, :m, :3] = r["pos"]
            targets[section, :m, 3:] = r["ori"]
            weights[section, :m] = r["weights"]
        self.indices = wp.array(ids, dtype=int)
        self.mounts = wp.array(mounts, dtype=wp.transform)
        self.targets = wp.array(targets, dtype=wp.transform)
        self.weights = wp.array(weights, dtype=wp.vec2)
        self.starts = wp.zeros((a.worlds, width), dtype=wp.vec3)
        self.loss = wp.zeros((a.worlds, width), dtype=wp.vec2d)
        self.anneal = math.exp(-a.velocity_annealing_rate_s_inv * a.dt)

    def observe(self):
        wp.launch(
            score,
            dim=self.arm.worlds,
            inputs=[
                self.clock,
                self.arm.n,
                self.offsets,
                self.ticks,
                self.indices,
                self.mounts,
                self.targets,
                self.weights,
                self.radial,
                self.starts,
                self.arm.state_0.body_q,
                self.observed,
                self.loss,
            ],
        )

    def step(self):
        a = self.arm
        wp.launch(
            command,
            dim=a.worlds,
            inputs=[
                self.clock,
                a.dt,
                self.offsets,
                self.times,
                self.loads,
                self.cursor,
                a.material.forces,
            ],
        )
        a.substep(self.anneal)
        wp.launch(tick, dim=1, inputs=[self.clock])
        self.observe()

    def launch(self, configs):
        a = self.arm
        with wp.ScopedDevice(self.device):
            a.material.configure([cfg for cfg in configs for _ in self.trials])
            a.reset()
            # A captured pair always starts at the same ping-pong buffers.
            if not hasattr(self, "first"):
                self.first = a.state_0
            if a.state_0 is not self.first:
                a.state_0, a.state_1 = a.state_1, a.state_0
            wp.copy(a.state_0.joint_q, self.initial)
            a.state_0.joint_qd.zero_()
            newton.eval_fk(a.model, a.state_0.joint_q, a.state_0.joint_qd, a.state_0)
            wp.launch(
                initialize,
                dim=a.material.count * a.worlds,
                inputs=[self.initial, a.material.history],
            )
            self.clock.zero_()
            self.loss.zero_()
            wp.copy(self.cursor, self.start)
            wp.copy(self.observed, self.start)
            self.observe()
            remaining = self.steps
            if self.device.is_cuda and remaining >= 10:
                # Compile all kernels before capture, keeping buffers and parity fixed.
                self.step()
                self.step()
                remaining -= 2
                if self.graph is None:
                    with wp.ScopedCapture(device=self.device) as capture:
                        for _ in range(8):
                            self.step()
                    self.graph = capture.graph
                for _ in range(remaining // 8):
                    wp.capture_launch(self.graph)
                remaining %= 8
            for _ in range(remaining):
                self.step()

    def result(self):
        return (
            self.loss.numpy().copy().reshape(self.population, len(self.trials), -1, 2)
        )
