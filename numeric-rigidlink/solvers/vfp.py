"""Free-space final-transfer VFP solver. Native state is private to each arm."""

import ctypes as ct
import hashlib
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import warp as wp

from rotations import inverse, product, rotate, rotation_log
from spirob.geometry import read_link_geometry
from spirob.paths import ROOT

COEFFICIENTS = ROOT.parent / "data/digital-twin/models/vfp.bin"
# Fit uses motor IDs 0,2,1,3,4,5. Twin tendon columns use 0,2,3,5,4,1.
GUIDES = [0, 1, 5, 2, 4, 3]


@lru_cache(maxsize=1)
def library():
    with TemporaryDirectory() as directory:
        target = Path(directory) / "vfp.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(target),
            ],
            check=True,
        )
        lib = ct.CDLL(str(target))
    lib.state_size.restype = ct.c_size_t
    lib.init.argtypes = [ct.c_void_p] * 3
    lib.advance.argtypes = [ct.c_void_p] * 4 + [ct.c_double, ct.c_void_p]
    lib.init.restype = lib.advance.restype = None
    return lib


def vector(values, shape):
    values = np.ascontiguousarray(values, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite VFP inputs of shape {shape}")
    return values


class VFP:
    n = 20
    frame_dt = 1 / 60
    supports_contact = False

    def __init__(self, config):
        self.load_fit(config)
        self.lib = library()
        self.state = ct.create_string_buffer(self.lib.state_size())
        self.state_0 = SimpleNamespace(
            body_q=wp.empty(20, dtype=wp.transform, device="cpu")
        )
        self.reset()

    def load_fit(self, config):
        raw = COEFFICIENTS.read_bytes()
        if (
            len(raw) != 1223 * 8
            or hashlib.sha256(raw).hexdigest() != config["fit"]["sha256"]
        ):
            raise ValueError("Incorrect VFP coefficients")
        data = np.frombuffer(raw, dtype="<f8").astype(np.float64)
        self.model_data, self.settings = data[:1150], data[1150:]
        self.segment_lengths, _, self.radii = read_link_geometry()
        if not np.allclose(self.segment_lengths, data[:20]):
            raise ValueError("VFP link lengths differ from rig")
        self.length = self.segment_lengths.sum()
        self.link_half_lengths = self.segment_lengths / 2
        self.offset = np.zeros((20, 3))
        self.offset[:, 2] = -self.link_half_lengths
        self.body_indices = np.arange(20)
        self.tendon_angles = 2 * np.pi * np.arange(6) / 6
        self.ends = np.empty((20, 7))

    def initialize(self, initial, forces):
        initial = vector(initial, (19, 4))
        forces = vector(forces, (6,))
        self.lib.init(self.state, initial.ctypes.data, forces.ctypes.data)

    def integrate(self, forces, delta):
        forces = vector(forces, (6,))
        if not 0 <= delta <= 60:
            raise ValueError("Invalid VFP frame interval")
        self.lib.advance(
            self.model_data.ctypes.data,
            self.settings.ctypes.data,
            self.state,
            forces.ctypes.data,
            delta,
            self.ends.ctypes.data,
        )
        if not np.isfinite(self.ends).all():
            raise RuntimeError("Non-finite VFP pose")
        poses = self.state_0.body_q.numpy()
        poses[:] = self.ends
        poses[:, :3] -= rotate(self.ends[:, 3:], self.offset)

    def link_endpoints(self, poses):
        return poses[:, :3] + rotate(poses[:, 3:], self.offset)

    def bend_angles(self):
        q = self.ends[:, 3:]
        return rotation_log(product(inverse(q[:-1]), q[1:]))[:, :2]

    def reset(self):
        self.sim_time = 0.0
        self.applied_tensions = np.zeros(6)
        self.ramp_start = np.zeros(6)
        self.ramp_target = np.zeros(6)
        self.ramp_elapsed = np.zeros(6)
        self.initialize(np.tile([0, 0, 0, 1], (19, 1)), self.applied_tensions)
        self.integrate(self.applied_tensions, 0.0)

    def advance_frame(self, targets=None):
        if targets is not None:
            targets = vector(targets, (6,))
            changed = targets != self.ramp_target
            self.ramp_start[changed] = self.applied_tensions[changed]
            self.ramp_target[:] = targets
            self.ramp_elapsed[changed] = 0.0
            self.ramp_elapsed += self.frame_dt
            fraction = np.minimum(self.ramp_elapsed / 0.5, 1.0)
            self.applied_tensions = self.ramp_start + fraction * (
                targets - self.ramp_start
            )
        end = self.sim_time + self.frame_dt
        self.integrate(self.applied_tensions[GUIDES], end - self.sim_time)
        self.sim_time = end
