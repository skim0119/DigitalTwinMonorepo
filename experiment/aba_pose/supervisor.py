"""Independent guard for four-body feedback. No direct motor access.
Only an existing guarded rig can consume accepted setpoints.
"""

import numpy as np
from concurrent.futures import ThreadPoolExecutor
from controller import Loop, BASE, NAMES, world_to_model, phase
from mechanics import angle, mul, inv


def world_frame(msg):
    bodies = {p.name: p.pose for p in msg.poses}
    if any(n not in bodies for n in NAMES):
        raise RuntimeError("missing marker")

    def row(pose):
        p, q = pose.position, pose.orientation
        return [p.x, p.y, p.z, q.x, q.y, q.z, q.w]

    return np.array([row(bodies[k]) for k in NAMES])


def span_and_angle(z):
    return np.linalg.norm(
        np.diff(np.vstack([np.zeros(3), z[:, :3]]), axis=0), axis=1
    ), mul(inv(z[1, 3:]), z[2, 3:])


class Supervisor:
    """Runs at sensor rate. A separate worker performs the 4 Hz trajectory solves."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(1)
        self.loop = Loop()
        self.pending = None
        self.fault = None
        self.origin = None
        self.frame = None
        self.previous = None
        self.updated = None
        self.last_send = None
        self.last_load = None
        self.command = BASE.copy()
        self.target = BASE.copy()

    def stop(self, reason):
        self.fault = self.fault or reason
        raise RuntimeError(self.fault)

    def frame_in(self, world, stamp, received):
        if self.fault:
            self.stop(self.fault)
        if not np.isfinite([stamp, received]).all():
            self.stop("invalid timestamp")
        if self.frame is not None:
            delta = stamp - self.frame[1]
            if delta <= 0 or delta > 0.235 or not 0 < received - self.frame[2] <= 0.235:
                self.stop("four-body timing gap")
        try:
            z = world_to_model(world)
        except ValueError as exc:
            self.stop(str(exc))
        if self.previous is None or (world != self.previous).any(axis=1).all():
            self.previous = world.copy()
            self.updated = received
        if received - self.updated >= 0.235:
            self.stop("frozen rigid body")
        span, q = span_and_angle(z)
        if self.origin is None:
            self.origin = (span, q, z[-1, :3])
        s0, q0, p0 = self.origin
        travel = np.linalg.norm(z[-1, :3] - p0)
        radius = np.linalg.norm(z[-1, :2])
        deg = np.degrees(angle(q, q0))
        if (span < np.maximum([50, 116, 81], s0 - 4)).any() or (
            span > [59, 129, 90]
        ).any():
            self.stop("marker span")
        if travel > 70 or radius > 75 or z[-1, 2] > -235 or deg > 26:
            self.stop("geometry guard")
        self.factor = float(
            np.clip(
                min(
                    1.0,
                    1 - (116.65 - span[1]) * 0.55,
                    1 - (span[0] - 58.35) * 0.55,
                    1 - (travel - 52) * 0.035,
                    1 - (radius - 56) * 0.04,
                    1 - (82.25 - span[-1]) * 0.4,
                    1 - (deg - 12) * 0.08,
                ),
                0.35,
                1,
            )
        )
        self.frame = (world.copy(), stamp, received)

    def check(self, now, loads):
        if self.fault:
            self.stop(self.fault)
        if (
            self.frame is None
            or not np.isfinite(now)
            or not 0 <= now - self.updated < 0.235
        ):
            self.stop("stale pose")
        if (
            loads.shape != (6,)
            or not np.isfinite(loads).all()
            or loads.min() < -0.15
            or loads.max() >= 0.75
        ):
            self.stop("load guard")
        if self.last_load is not None:
            t, w = self.last_load
            if now < t or (now - t <= 0.04 and abs(w - loads).max() > 0.35):
                self.stop("abrupt load change")
        self.last_load = (now, loads.copy())

    def due(self, now, slot, last):
        """Use a recent observation near the slot, leaving time for the solve."""
        if self.frame is None or self.pending is not None:
            return False
        if now - slot > 0.12 or (last is not None and now - last > 0.32):
            self.stop("missed fresh observation")
        age = now - self.frame[2]
        return (
            0 <= age <= 0.045
            and now >= slot - 0.035
            and (last is None or now - last >= 0.19)
        )

    def request(self, now, loads):
        self.check(now, loads)
        if self.pending is not None:
            self.stop("overlapping solves")
        w, s, r = self.frame
        self.source = r
        self.pending = self.pool.submit(
            self.loop.tick, w, loads.copy(), self.command.copy(), s, r, now
        )

    def refresh(self, now, loads):
        self.check(now, loads)
        dt = 0.01 if self.last_send is None else now - self.last_send
        if not 0 < dt < 0.20:
            self.stop("refresh timeout")
        event = None
        if self.pending is not None:
            if now - self.source >= 0.235:
                self.stop("expired solve")
            if self.pending.done():
                try:
                    u, g, k, z = self.pending.result()
                except Exception as exc:
                    self.stop(str(exc))
                self.pending = None
                if (
                    not np.isfinite(u).all()
                    or u.min() < 0.09999
                    or u.max() > 0.67
                    or u.sum() > 1.95
                ):
                    self.stop("setpoint guard")
                self.target = u.copy()
                event = (
                    self.loop.j - 1,
                    phase(self.loop.j - 1),
                    g,
                    k,
                    z,
                    u,
                    self.loop.policy.bank[k].y[154:192].copy(),
                )
        wanted = BASE + self.factor * (self.target - BASE)
        self.command += np.clip(
            wanted - self.command, -0.5 * min(dt, 0.025), 0.5 * min(dt, 0.025)
        )
        if self.command.sum() > 1.95 or self.command.max() > 0.67:
            self.stop("interpolated command guard")
        self.last_send = now
        return self.command.copy(), event

    def close(self):
        self.fault = self.fault or "closed"
        self.pool.shutdown(wait=True, cancel_futures=True)
