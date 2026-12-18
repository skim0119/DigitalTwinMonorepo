"""Four Hz outer loop. Only the independent supervisor can publish actuator targets."""

import time
import numpy as np
from mechanics import Twin, Policy, angle, inv, mul, rotate, target

BASE = np.full(6, 0.1)
NAMES = ("arm_base", "arm_L1", "arm_L3", "arm_tip")
YAW = np.r_[
    0.0,
    0.0,
    np.sin(np.deg2rad(99.1986309311401) / 2),
    np.cos(np.deg2rad(99.1986309311401) / 2),
]
DT = 0.25
COUNT = 1492


def world_to_model(world):
    w = np.asarray(world, float)
    if (
        w.shape != (4, 7)
        or not np.isfinite(w).all()
        or np.max(abs(np.linalg.norm(w[:, 3:], axis=1) - 1)) > 0.02
    ):
        raise ValueError("invalid rigid bodies")
    q = w[:, 3:] / np.linalg.norm(w[:, 3:], axis=1)[:, None]
    base = mul(inv(YAW), inv(q[0]))
    return np.c_[1000 * rotate(base, w[1:, :3] - w[0, :3]), mul(base, q[1:])]


def ref(t):
    return target(t if t < 252 else min(72, t - 252), 36, 115)


def history(b, i, peak):
    for j in range(1, 97):
        cmd = BASE.copy()
        cmd[i] = np.interp(j * DT, [0, 7, 12, 19, 24], [0.1, peak, peak, 0.1, 0.1])
        b.update(cmd, DT)


def bank(law):
    p = Policy("bank", 65, 1, 0.92, law)
    for i, b in enumerate(p.bank):
        history(b, i, 1.0)
    p.bank.append(Twin(law))
    p.logw = np.zeros(7)
    return p


def predict(b, u):
    state = b.st.copy()
    out = b.y.copy()
    try:
        p = b.update(u, DT)[147:154]
        q = b.update(u, 1 - DT)[147:154]
        return np.r_[out[147:154], p, q, out[154:192]]
    finally:
        b.st[:] = state
        b.y[:] = out


def phase(j):
    t = j * DT
    if t < 10:
        return "preload", 0, None
    if 82 <= t < 106:
        return "bend", 0, None
    if t >= 358:
        return "release", 0, None
    a = t - 10 - (24 if t >= 106 else 0)
    return ("B" if 180 <= a < 252 else "A"), int(a // 36) + 1, a


class Loop:
    def __init__(self):
        self.policy = bank("VFP")
        self.j = 0
        self.last = None
        self.failed = False

    def tick(self, world, loads, applied, stamp, received, now):
        if self.failed or self.j >= COUNT:
            raise RuntimeError("inactive")
        self.failed = True
        if (
            not np.isfinite([now, stamp, received]).all()
            or not 0 <= now - received < 0.235
        ):
            raise RuntimeError("stale or invalid pose")
        if self.last is not None and (
            stamp <= self.last[0] or not 0.18 <= now - self.last[1] <= 0.32
        ):
            raise RuntimeError("nonmonotonic pose or late planner")
        z = world_to_model(world)
        loads = np.array(loads, float)
        applied = np.array(applied, float)
        if (
            loads.shape != (6,)
            or applied.shape != (6,)
            or not np.isfinite([loads, applied]).all()
            or loads.min() < -0.15
            or loads.max() >= 2.0
        ):
            raise RuntimeError("bad telemetry")
        check_command(applied)
        ctrl = self.policy
        ctrl.u = applied.copy()
        ctrl.observe(loads, z, 0 if self.last is None else now - self.last[1])
        self.last = (stamp, now)
        t = self.j * DT
        stage, lap, a = phase(self.j)
        goal = np.full(7, np.nan)
        if stage == "preload":
            u = BASE.copy()
        elif stage == "bend":
            if t == 82:
                self.entry = applied.copy()
            bend = BASE.copy()
            bend[5] = 1.05
            s = t + DT - 82
            u = (
                self.entry + (bend - self.entry) * s / 7
                if s < 7
                else bend
                if s < 12
                else bend + (BASE - bend) * min(1, (s - 12) / 7)
            )
        elif stage == "release":
            if t == 358:
                self.entry = applied.copy()
            u = self.entry + (BASE - self.entry) * min(1, (t + DT - 358) / 4)
        else:
            goal = ref(a)
            u = ctrl.command(z, ref(min(72, a + 1) if t < 82 else a + 1), DT)
        check_command(u)
        if abs(u - applied).max() > 0.125001:
            raise RuntimeError("slew violation")
        self.j += 1
        self.failed = False
        return u, goal, ctrl.idx, z


def check_command(u):
    if (
        u.shape != (6,)
        or not np.isfinite(u).all()
        or u.min() < 0.099999
        or u.max() > 1.550001
        or u.sum() > 3.050001
    ):
        raise RuntimeError("outside numerical envelope")


def shadow_predictions(z, loads, applied, commands):
    """Replay after acquisition so predictor cost cannot delay the motor supervisor."""
    out = {}
    for law in ["VFP", "VF", "VP"]:
        p = bank(law)
        rows = []
        cold = []
        for j, u in enumerate(commands):
            p.u = applied[j].copy()
            p.observe(loads[j], z[j], DT if j else 0.0)
            rows.append(predict(p.bank[p.idx], u))
            if law == "VFP":
                cold.append(predict(p.bank[6], u))
        out[law] = np.stack(rows)
        if cold:
            out["cold"] = np.stack(cold)
    return out
