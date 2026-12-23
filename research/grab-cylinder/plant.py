"""One streaming study arm. No network or hardware interfaces."""

import ctypes as ct
from copy import copy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from target import ROOT, axis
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


@lru_cache
def native():
    with TemporaryDirectory() as folder:
        out = Path(folder) / "dynamics.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("dynamics.cpp")),
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ct.CDLL(str(out))
    lib.system_bytes.restype = ct.c_size_t
    lib.start.argtypes = [ct.c_void_p] * 2
    lib.rest_curvature.argtypes = [ct.c_void_p] * 2
    lib.rest_curvature.restype = None
    lib.step.argtypes = (
        [ct.c_void_p] * 6
        + [ct.c_int, ct.c_int, ct.c_double, ct.c_int]
        + [ct.c_void_p] * 2
    )
    lib.gaps.argtypes = [ct.c_void_p] * 3 + [ct.c_int, ct.c_void_p]
    lib.gaps.restype = None
    lib.start.restype = lib.step.restype = None
    return lib


class Arm:
    def __init__(self, target, *, fit="vfp", hz=240, dynamic=True, stiffness=20000.0):
        self.lib = native()
        self.params = parameters(fit)
        self.target = target
        self.cyl = np.r_[
            target.position,
            axis(target),
            target.radius_mm / 1000,
            target.height_mm / 2000,
            target.friction,
            stiffness,
            RADII,
        ]
        self.hz, self.dynamic = hz, dynamic
        self.state = ct.create_string_buffer(self.lib.system_bytes())
        self.reset()

    def reset(self):
        self.lib.start(self.state, np.zeros(6).ctypes.data_as(ct.c_void_p))

    def reset_curved(self, local_rotations):
        a = np.ascontiguousarray(local_rotations, dtype="d")
        if a.shape != (len(LENGTHS) - 1, 3) or not np.isfinite(a).all():
            raise ValueError("Expected one local rotation vector per joint")
        self.reset()
        self.lib.rest_curvature(self.state, a.ctypes.data_as(ct.c_void_p))

    def fork(self):
        """Branch a prediction without changing this arm. System owns no pointers."""
        branch = copy(self)
        branch.state = ct.create_string_buffer(self.state.raw, len(self.state))
        return branch

    def advance(self, forces, stride=1):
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
        guides = np.ascontiguousarray(f[:, GUIDES])
        n = len(f) // stride
        poses = np.empty((n, 20, 7))
        normal = np.empty((n, 20))
        self.lib.step(
            *(p.ctypes.data for p in self.params),
            self.state,
            self.cyl.ctypes.data,
            guides.ctypes.data,
            n,
            stride,
            1 / self.hz,
            self.dynamic,
            poses.ctypes.data,
            normal.ctypes.data,
        )
        if not np.isfinite(poses).all() or not np.isfinite(normal).all():
            raise RuntimeError("Non-finite state")
        return poses, normal

    def surface(self, poses):
        p = np.ascontiguousarray(poses, dtype="d")
        if p.shape[1:] != (20, 7):
            raise ValueError("Expected world endpoint poses")
        hits = np.empty_like(p)
        self.lib.gaps(
            self.params[0].ctypes.data,
            self.cyl.ctypes.data,
            p.ctypes.data,
            len(p),
            hits.ctypes.data,
        )
        return hits
