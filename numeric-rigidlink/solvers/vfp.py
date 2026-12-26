"""Shared VFP geometry, calibrated coefficients and frame controls."""
import hashlib
import numpy as np

from rotations import inverse, product, rotate, rotation_log
from spirob.geometry import read_link_geometry
from spirob.paths import ROOT

COEFFICIENTS = ROOT.parent / "data/digital-twin/models/vfp.bin"
# Fit uses motor IDs 0,2,1,3,4,5. Twin tendon columns use 0,2,3,5,4,1.
GUIDES = [0, 1, 5, 2, 4, 3]


def vector(values, shape):
    values = np.ascontiguousarray(values, dtype=np.float64)
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite VFP inputs of shape {shape}")
    return values


class VFP:
    n = 20
    frame_dt = 1 / 60
    supports_contact = False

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
