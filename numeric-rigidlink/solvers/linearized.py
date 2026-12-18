"""Local affine tip-position predictor for a single MPC force move."""

from dataclasses import dataclass

import numpy as np

from solvers.rollout import branch_from, tips


def tip_rollout(plant, nominal_n, substeps):
    """Replay frame-held six-channel forces from a copy of the live plant."""
    forces = np.asarray(nominal_n)
    if substeps != plant.substeps:
        raise ValueError("Use the plant integration rate")
    count = forces.shape[1] if forces.ndim == 3 else 1
    model = branch_from(plant, count)
    result = []
    for force in forces:
        model.applied_tensions[:] = force
        model.advance_frame()
        result.append(tips(model))
    return np.asarray(result) if forces.ndim == 3 else np.asarray(result)[:, 0]


@dataclass
class LinearizedTip:
    nominal_m: np.ndarray
    jacobian_m_per_n: np.ndarray

    @classmethod
    def build(cls, plant, nominal_n, substeps, epsilon_n=0.001):
        """Differentiate the whole trajectory against a constant six-force offset."""
        nominal_n = np.asarray(nominal_n, dtype=float)
        if nominal_n.ndim != 2 or nominal_n.shape[1] != 6 or not len(nominal_n):
            raise ValueError("Expected a nonempty (frames, 6) nominal force trajectory")
        if not np.isfinite(nominal_n).all() or (nominal_n < 0).any():
            raise ValueError("Nominal tensions must be finite and nonnegative")
        if substeps < 1 or not np.isfinite(epsilon_n) or epsilon_n <= 0:
            raise ValueError("Positive substeps and finite positive epsilon required")
        steps = np.eye(6) * epsilon_n
        plus = nominal_n[:, None, :] + steps
        minus = np.where(
            (nominal_n.min(axis=0) >= epsilon_n)[None, :, None],
            nominal_n[:, None, :] - steps,
            nominal_n[:, None, :],
        )
        poses = tip_rollout(
            plant,
            np.concatenate([nominal_n[:, None, :], plus, minus], axis=1),
            substeps,
        )
        widths = np.where(nominal_n.min(axis=0) >= epsilon_n, 2.0, 1.0) * epsilon_n
        return cls(
            poses[:, 0], (poses[:, 1:7] - poses[:, 7:]).transpose(0, 2, 1) / widths
        )

    def predict(self, delta_n):
        """Return tip xyz in metres after each frame for one held move in newtons."""
        delta_n = np.asarray(delta_n, dtype=float)
        if delta_n.shape != (6,) or not np.isfinite(delta_n).all():
            raise ValueError("Expected six finite force offsets")
        return self.nominal_m + self.jacobian_m_per_n @ delta_n
