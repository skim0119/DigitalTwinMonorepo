"""One streaming study arm. No network or hardware interfaces."""

from functools import lru_cache
import threading
import os
import warp as wp
from scipy.spatial.transform import Rotation
from copy import copy
from hashlib import sha256
import json

import numpy as np

from target import ROOT
from environment import colliders
from simulation import build_simulation
from spirob.config import load_config
from solvers.cylinder_contact import surfaces
from rotations import rotate
from solvers.vfp import COEFFICIENTS, GUIDES
from spirob.geometry import read_link_geometry, MAX_TENDON_FORCE_N
from spirob.paths import CONFIGS

DATA = ROOT / "data/plasticity-estimation"
TRANSMISSION = DATA / "transmission/selected.json"
PROFILE = DATA / "mechanism-l2/cma-4219b/profile/VFP1.json"
NAMES = [
    "friction_transition_shift_N",
    "presliding_stiffness_delta",
    "breakaway_delta",
    "play_fraction",
    "routing_loss_fraction",
    "high_gain_delta",
    "sliding_limit_delta",
    *(f"high_gain_delta_index_{i}" for i in range(6)),
]
LENGTHS, _, RADII = read_link_geometry()


def verified(path, digest):
    blob = path.read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError(f"Unexpected fit at {path}")
    return blob


@lru_cache
def parameters(fit):
    # The deployed VFP, extended routing/friction, and the subsequent L2
    # sensitivity study. Keep the frozen data entirely outside this project.
    digest = json.loads((CONFIGS / "vfp.json").read_text())["fit"]["sha256"]
    data = np.frombuffer(verified(COEFFICIENTS, digest), "<f8").astype("d")
    if data.size != 1223 or not np.allclose(data[:20], LENGTHS):
        raise ValueError("Wrong VFP geometry")
    m, p = data[:1150], data[1150:]
    if fit == "vfp":
        return m, p, np.zeros(13)
    delta = json.loads(
        verified(
            TRANSMISSION,
            "292cb506da2845717c8e54751d6a5c2da028b2b82327efc1f590a1f5f1254ab4",
        )
    )
    x = np.array([delta["parameters"][key] for key in NAMES])
    if fit == "transmission":
        return m, p, x
    if fit != "profile":
        raise ValueError(f"Unknown fit {fit}")
    # Dec 21 profile with minimum training loss, fixed yield at 1.25%.
    study = json.loads(
        verified(
            PROFILE, "dd106a1c7481b2d2528c5e13b7e463e9869cd3f58fc79aebe21d7573981fd388"
        )
    )
    v = np.array(study["1.25"][1])
    scale = [0.55, 0.45, 1.5, 0.3, 0.3, 1.8, 1.8, 2, 2, 1.8, 1.8, 2, 2, 4.6, 2.5]
    k, t, d, h, low, r, s, i, j, f, g, u, w, y, a = np.exp(v * scale)
    m[743:800].reshape(19, 3)[:, :2] *= k * t ** np.linspace(-1, 1, 19)[:, None]
    p[-1] *= d
    p[:6] *= h
    p[6:12] *= low
    m[1142:1144] *= [r, s]
    m[1028:1085] *= i
    m[1085:1142] *= j
    m[800:819] *= f
    p[15:34] *= g
    p[34:72] *= u
    x[3] *= w
    m[895:952] *= y
    m[952:1009] *= a
    return m, p, x


# Solver scratch is thread-local. Branches share only immutable snapshots.
_local = threading.local()
_build_lock = threading.RLock()


class Replay:
    """Fixed buffers keep captured CPU and CUDA operations independent of trial length."""

    size = 32

    def __init__(self, robot, dt):
        self.width = 6 * robot.worlds
        self.links = 20 * robot.worlds
        self.inputs = wp.empty((self.size, self.width), dtype=float)
        self.poses = wp.empty((self.size, self.links), dtype=wp.transform)
        self.loads = wp.empty((self.size, self.links), dtype=wp.vec3)
        # Warm lazy allocations, then restore the snapshot in Arm.advance.
        robot.step(dt)
        robot.step(dt)
        with wp.ScopedCapture(device=robot.device, force_module_load=False) as capture:
            for i in range(self.size):
                wp.copy(
                    robot.load, self.inputs, src_offset=i * self.width, count=self.width
                )
                robot.step(dt)
                wp.copy(
                    self.poses,
                    robot.state_0.body_q,
                    dest_offset=i * self.links,
                    count=self.links,
                )
                wp.copy(
                    self.loads,
                    robot.cylinder.forces,
                    dest_offset=i * self.links,
                    count=self.links,
                )
        self.graph = capture.graph

    def play(self, robot, f, dt):
        n = len(f)
        p = np.empty((n, self.links, 7))
        loads = np.empty((n, self.links))
        full = n - n % self.size
        for i in range(0, full, self.size):
            self.inputs.assign(f[i : i + self.size])
            # CPU graph replay calls native code and does not record new
            # launches. Other branches can replay on independent buffers.
            if robot.device.is_cpu:
                _build_lock.release()
                try:
                    wp.capture_launch(self.graph)
                finally:
                    _build_lock.acquire()
            else:
                wp.capture_launch(self.graph)
            p[i : i + self.size] = self.poses.numpy()
            loads[i : i + self.size] = self.loads.numpy()[:, :, 0]
        for i in range(full, n):
            robot.load.assign(f[i])
            robot.step(dt)
            p[i] = robot.state_0.body_q.numpy()
            loads[i] = robot.cylinder.forces.numpy()[:, 0]
        return p, loads


def engine(arm, worlds=1):
    key = (arm.target, arm.fit, arm.dynamic, arm.stiffness, arm.device, worlds)
    if getattr(_local, "key", None) != key:
        with _build_lock, wp.ScopedDevice(arm.device):
            cfg = load_config(CONFIGS / "newton-vfp.json")
            cfg["solver"]["device"] = arm.device
            robot = build_simulation(
                cfg, scene_objects=colliders([arm.target]), worlds=worlds
            )
            m, p, x = parameters(arm.fit)
            robot.coeffs.assign(np.r_[m, p].astype(np.float32))
            robot.extra.assign(x.astype(np.float32))
            robot.dynamic = arm.dynamic
            robot.cylinder.stiffness = arm.stiffness
            _local.robot = robot
            _local.key = key
    return _local.robot


def fields(robot):
    return (
        robot.state_0.joint_q,
        robot.state_0.joint_qd,
        robot.ref,
        robot.history,
        robot.held,
    )


class Arm:
    def __init__(
        self, target, *, fit="vfp", hz=240, dynamic=True, stiffness=20000.0, device=None
    ):
        self.target = target
        self.device = device or os.environ.get("SPIROB_PLANNER_DEVICE", "cpu")
        self.fit = fit
        self.hz = hz
        self.dynamic = dynamic
        self.stiffness = float(stiffness)
        if not target.contact or hz <= 0 or not np.isfinite(stiffness) or stiffness < 0:
            raise ValueError(
                "Expected a contact cylinder, positive rate and nonnegative stiffness"
            )
        self.reset()

    def reset(self):
        self.reset_curved(np.zeros((19, 3)))

    def reset_curved(self, local_rotations):
        a = np.asarray(local_rotations, dtype=float)
        if a.shape != (19, 3) or not np.isfinite(a).all():
            raise ValueError("Expected one local rotation vector per joint")
        q = Rotation.from_rotvec(a).as_quat().astype(np.float32)
        self.state = (
            q.ravel(),
            np.zeros(57, np.float32),
            q,
            np.zeros((19, 7, 3), np.float32),
            np.zeros((19, 6), np.float32),
        )

    def fork(self):
        return copy(self)

    @staticmethod
    def validate(forces, stride):
        f = np.asarray(forces, dtype=float)
        if (
            f.ndim != 2
            or f.shape[1] != 6
            or not len(f)
            or stride < 1
            or len(f) % stride
            or not np.all((f >= 0) & (f <= MAX_TENDON_FORCE_N))
        ):
            raise ValueError(
                "Expected complete frames of six valid tendon tensions in N"
            )
        return f

    def advance(self, forces, stride=1):
        f = self.validate(forces, stride)
        return self._run(f[:, None, :], stride, True)[0]

    def predict_from(self, starts, commands, stride=1):
        """Equal-duration predictions from different histories on the same model."""
        if not self.dynamic or not starts or len(starts) != len(commands):
            raise ValueError("Expected paired dynamic arm states and commands")
        for a in starts:
            if (a.target, a.fit, a.hz, a.stiffness, a.dynamic) != (
                self.target, self.fit, self.hz, self.stiffness, self.dynamic
            ):
                raise ValueError("All starts must use the same arm and cylinder")
        f = np.stack([self.validate(command, stride) for command in commands], axis=1)
        return self._run(f, stride, False, initial=[a.state for a in starts])

    def predict_many(self, commands, stride=1):
        """Predict independent branches. Padding is discarded before observation."""
        lengths = [len(self.validate(f, stride)) for f in commands]
        if not lengths:
            return []
        if not self.dynamic:
            return [self.fork().advance(f, stride) for f in commands]
        batch = np.zeros((max(lengths), len(commands), 6))
        for i, f in enumerate(commands):
            batch[: lengths[i], i] = f
        results = self._run(batch, stride, False)
        return [
            (p[: n // stride], loads[: n // stride])
            for (p, loads), n in zip(results, lengths, strict=True)
        ]

    def branch(self, initial, commands):
        """Advance equal-length dynamic branches and take independent snapshots."""
        if not self.dynamic or not commands or len(initial) != len(commands):
            raise ValueError("Expected paired dynamic branch states and commands")
        controls = np.stack([self.validate(f, 1) for f in commands], axis=1)
        final = []
        runs = self._run(controls, 1, False, initial, snapshots=final)
        return runs, final

    def _run(self, f, stride, commit, initial=None, snapshots=None):
        worlds = f.shape[1]
        with _build_lock, wp.ScopedDevice(self.device):
            robot = engine(self, worlds)
            dt = 1 / self.hz
            key = (id(robot.state_0), dt)
            if key not in robot.graphs:
                robot.graphs[key] = Replay(robot, dt)
            if initial is None:
                initial = [self.state] * worlds
            if len(initial) != worlds or (commit and worlds != 1):
                raise ValueError("Expected one starting state per world")
            for dest, arrays in zip(fields(robot), zip(*initial, strict=True), strict=True):
                dest.assign(arrays[0] if worlds == 1 else np.concatenate(arrays))
            robot.fk()
            poses, loads = robot.graphs[key].play(
                robot,
                np.ascontiguousarray(
                    f[:, :, GUIDES].reshape(len(f), -1), dtype=np.float32
                ),
                dt,
            )
            p = poses[stride - 1 :: stride].reshape(-1, worlds, 20, 7)
            p[..., 3:] /= np.linalg.norm(p[..., 3:], axis=-1, keepdims=True)
            p[..., :3] = np.cumsum(rotate(p[..., 3:], 2 * robot.offset), axis=2)
            normal = loads[stride - 1 :: stride].reshape(-1, worlds, 20)
            if not np.isfinite(p).all() or not np.isfinite(normal).all():
                if not commit:
                    raise FloatingPointError("Non-finite Newton VFP batch")
                raise RuntimeError("Non-finite Newton VFP state")
            if commit:
                self.state = tuple(x.numpy().copy() for x in fields(robot))
            if snapshots is not None:
                arrays = [field.numpy().reshape((worlds, *template.shape))
                          for field, template in zip(fields(robot), self.state, strict=True)]
                snapshots.extend(tuple(arr[i].copy() for arr in arrays) for i in range(worlds))
            return [(p[:, i], normal[:, i]) for i in range(worlds)]

    def surface(self, poses):
        p = np.ascontiguousarray(poses, dtype=np.float32)
        if p.shape[1:] != (20, 7):
            raise ValueError("Expected world endpoint poses")
        with _build_lock, wp.ScopedDevice(self.device):
            # The surface query only needs geometry. Reuse the most recent batch.
            robot = engine(self, getattr(getattr(_local, "robot", None), "worlds", 1))
            c = robot.cylinder
            result = wp.empty(p.shape, dtype=float)
            wp.launch(
                surfaces,
                p.shape[:2],
                inputs=[
                    wp.array(p, dtype=wp.transform),
                    c.radii,
                    robot.coeffs,
                    *c.params,
                    result,
                ],
            )
            return result.numpy().astype(float)
