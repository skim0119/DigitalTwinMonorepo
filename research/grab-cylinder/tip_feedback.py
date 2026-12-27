"""Bounded outer-loop tip tracking. All tension vectors are in motor order."""
import numpy as np

import rig


def settings(gain, limit, wrap):
    p = np.array([gain, limit, wrap], dtype=float)
    if not (np.isfinite(p).all() and (p > 0).all() and (p <= [1, .3, 1]).all()):
        raise ValueError("Check tip gain, correction limit and wrap gain.")
    return dict(gain=float(gain), limit=float(limit), wrap=float(wrap))


class Tracker:
    def __init__(self, plan, count, trial, ceiling):
        self.ref = np.asarray(plan["reference_mm"], dtype=float)
        self.jac = np.asarray(plan["jacobian"], dtype=float)
        self.ticks = np.asarray(plan["ticks"], dtype=float)
        if (self.ref.shape != (count, 3) or self.ticks.ndim != 1 or not len(self.ticks)
                or self.ticks[0] != 0 or self.ticks[-1] >= count
                or not (np.diff(self.ticks) > 0).all()
                or self.jac.shape != (len(self.ticks), 3, 6)
                or not all(np.isfinite(x).all() for x in (self.ref, self.jac, self.ticks))):
            raise ValueError("Invalid tip tracking reference")
        self.params = settings(**plan["settings"])
        self.hold, self.release = trial["hold"], trial["release"]
        self.ceiling = ceiling
        self.delta = np.zeros(6)

    def update(self, sample, row, tip, age, dt):
        """Compare against the capture-time reference and steer the upcoming motion."""
        p = self.params
        error = None
        desired = np.zeros(6)
        if tip is not None and 0 <= age <= .08 and np.isfinite(tip).all():
            at = max(0., sample - age * rig.RATE)
            k = int(at)
            ref = self.ref[k] + (at-k)*(self.ref[min(k+1, len(self.ref)-1)]-self.ref[k])
            error = ref - tip
            i = max(0, np.searchsorted(self.ticks, sample, side="right")-1)
            j = self.jac[i]
            # Damping in mm/kgf limits weak and unobservable directions.
            u = j.T @ np.linalg.solve(j @ j.T + 25**2*np.eye(3), error)
            phase = np.clip((self.hold-sample)/rig.RATE, 0, 1)
            gain = p["gain"] * (p["wrap"] + (1-p["wrap"])*phase)
            desired = np.clip(gain*u, -p["limit"], p["limit"])
        # Smooth reacquisition, decay on missing data, taper to zero before release.
        fade = np.clip((self.release-sample)/rig.RATE, 0, 1)
        change = min(dt, 1/rig.RATE)*.6
        self.delta += np.clip(.25*(desired*fade-self.delta), -change, change)
        self.delta = np.clip(self.delta, -fade*p["limit"], fade*p["limit"])
        out = np.clip(row+self.delta, 0, self.ceiling)
        self.delta = out-row
        return out, dict(nominal_kgf=row.tolist(), correction_kgf=self.delta.tolist(),
                         tip_error_mm=None if error is None else error.tolist(),
                         tip_age_s=None if error is None else float(age))
