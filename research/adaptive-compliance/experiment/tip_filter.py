"""Measured-only updates for an unlabeled tip. Units are mm, seconds and ns."""

import numpy as np


class TipFilter:
    """Three independent position/velocity filters sharing one 2x2 covariance."""

    def __init__(self):
        self.stamp = None
        self.pending = []
        self.recovered = False
        self.noise = 0.15**2

    def missing(self):
        self.pending.clear()

    def update(self, t, xyz):
        self.recovered = False
        if xyz is None or not np.isfinite(xyz).all():
            self.missing()
            return None
        if self.stamp is None:
            self.state = np.array([xyz, np.zeros(3)])
            self.cov = np.diag([self.noise, 300.0**2])
        else:
            dt = (t - self.stamp) * 1e-9
            if not 0 < dt < 0.25:
                self.missing()
                return None
            F = np.array([[1.0, dt], [0.0, 1.0]])
            # Acceleration uncertainty allows rapid changes of direction.
            accel = np.array([dt**2 / 2, dt]) * 12000
            P = F @ self.cov @ F.T + np.outer(accel, accel)
            pred = F @ self.state
            innovation = xyz - pred[0]
            jump = np.linalg.norm(xyz - self.state[0])
            if jump > 5 and (
                self.pending or np.linalg.norm(innovation) > 3 or dt > 0.03
            ):
                # Confirm a new track independently of the pre-dropout heading.
                if jump > 5 + 700 * dt:
                    self.missing()
                    return None
                if self.pending:
                    last, point = self.pending[-1]
                    gap = (t - last) * 1e-9
                    if not 0 < gap <= 0.07 or np.linalg.norm(xyz - point) > min(
                        20, 3 + 700 * gap
                    ):
                        self.missing()
                        return None
                self.pending.append((t, xyz.copy()))
                span = (t - self.pending[0][0]) * 1e-9
                if len(self.pending) < 5 or span < 0.02:
                    return None
                self.state = np.array([xyz, (xyz - self.pending[0][1]) / span])
                self.cov = np.diag([self.noise, 300.0**2])
                self.recovered = True
            else:
                gain = P[:, 0] / (P[0, 0] + self.noise)
                self.state = pred + np.outer(gain, innovation)
                self.cov = P - np.outer(gain, P[0])
        self.pending.clear()
        self.stamp = t
        return self.state[0].copy()
