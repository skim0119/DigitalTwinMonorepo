"""Guarded prospective transfer trial on the four-marker SpiRob installation."""

from pathlib import Path
import argparse
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from experiment.retune import ROOT, ORDER, trial, check_load

BASE = np.full(6, 0.10)
BODIES = ("arm_base", "arm_L1", "arm_L3", "arm_tip")
# Balanced Williams sequences, labels and row order randomized once before testing.
CONDITIONS = ("RX", "LY", "RY", "LX")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
BLOCKS = tuple(tuple(CONDITIONS[i] for i in ORDERS[j]) for j in (1, 3, 0, 2))


def target(index, value):
    a = BASE.copy()
    a[index] = value
    return a


def continuation(direction):
    i, j = (0, 5) if direction == "X" else (5, 0)
    return [
        ("rise", 1.3, target(i, 0.33)),
        ("peak", 1.4, target(i, 0.33)),
        ("reverse", 2.0, target(j, 0.25)),
        ("hold", 1.4, target(j, 0.25)),
        ("down", 1.6, BASE),
        ("recover", 6.0, BASE),
    ]


def schedule(start=1, recover=False):
    if recover:
        return [("ease_to_preload", 8.0, BASE), ("final", 5.0, BASE)]
    steps = [("baseline", 12.0, BASE)]
    for b, block in enumerate(BLOCKS, 1):
        if b < start:
            continue
        for condition in block:
            prep = target([1, 4] if condition[0] == "R" else [2, 3], 0.33)
            items = [
                ("prepare", 1.6, prep),
                ("dwell", 1.6, prep),
                ("release", 1.6, BASE),
                ("observe", 6.0, BASE),
            ] + continuation(condition[1])
            steps.extend(
                (f"b{b}_{condition}_{tag}", seconds, u) for tag, seconds, u in items
            )
    steps.append(("final", 12.0, BASE))
    return steps


def validate(steps):
    last = BASE
    for name, d, u in steps:
        if not (
            d > 0
            and u.shape == (6,)
            and np.isfinite(u).all()
            and u.min() >= 0.1
            and u.max() <= 0.33
            and u.sum() <= 1.06 + 1e-9
            and (u > 0.10001).sum() <= 2
            and np.max(abs(u - last)) / d <= 0.5
        ):
            raise ValueError(name)
        last = u
    if not np.array_equal(last, BASE):
        raise ValueError("Missing final preload")


class Guard:
    recording_timeout = 0.235
    qualification_gap = 0.215
    markers = BODIES

    def __init__(self):
        self.origin = self.previous = self.last = self.fresh = self.stable = None
        self.qualified = False
        self.factor = 1.0
        self.n = 0

    def update(self, entry, now):
        bodies = {x["name"]: x for x in entry["bodies"]}
        if any(key not in bodies for key in self.markers):
            raise RuntimeError("Missing marker")
        a = np.array(
            [bodies[k]["position_m"] + bodies[k]["quaternion_xyzw"] for k in self.markers],
            float,
        )
        if (
            not np.isfinite(a).all()
            or np.max(abs(np.linalg.norm(a[:, 3:], axis=1) - 1)) > 0.02
        ):
            raise RuntimeError("Invalid marker")
        if self.previous is not None:
            gap = max(
                now - self.previous[0],
                (entry["stamp"] - self.previous[1]) * 1.0e-9,
                now - self.fresh,
            )
            if gap > self.recording_timeout and self.qualified:
                raise RuntimeError(f"Marker gap {gap:.4f}")
            if gap > self.qualification_gap or entry["stamp"] <= self.previous[1]:
                self.stable = None
        if self.stable is None:
            self.stable = now
        if self.last is None or (
            (a != self.last).any(axis=1).all() and entry["stamp"] > self.previous[1]
        ):
            self.last = a
            self.fresh = now
            self.n += 1
        self.previous = (now, entry["stamp"])
        self.geometry(a)

    def geometry(self, a):
        r = Rotation.from_quat(a[:, 3:])
        p = r[0].inv().apply((a[3, :3] - a[0, :3]) * 1000)
        rel = r[2].inv() * r[3]
        spans = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1) * 1000
        if self.origin is None:
            self.origin = p, rel, spans
        travel = np.linalg.norm(p - self.origin[0])
        angle = np.degrees((self.origin[1].inv() * rel).magnitude())
        if (
            (spans > [59, 129, 90]).any()
            or (spans < np.maximum([50, 116, 81], self.origin[2] - 4)).any()
            or angle > 26
            or travel > 70
            or np.linalg.norm(p[:2]) > 75
            or p[2] > -235
        ):
            raise RuntimeError(f"Motion limit {spans} {angle} {travel} {p}")
        self.factor = float(
            np.clip(
                min(
                    1.0,
                    1.0 - max(0.0, 116.65 - spans[1]) * 0.55,
                    1.0 - max(0.0, spans[0] - 58.35) * 0.55,
                    1.0 - max(0.0, travel - 52) * 0.035,
                    1.0 - max(0.0, np.linalg.norm(p[:2]) - 56) * 0.04,
                    1.0 - max(0.0, 82.25 - spans[-1]) * 0.4,
                    1.0 - max(0.0, angle - 12) * 0.08,
                ),
                0.35,
                1.0,
            )
        )


def record(rig, steps, recovery, *, cycles=None, on_preload=None):
    guard = Guard() if cycles is None else cycles
    if cycles is not None and recovery:
        # Only allow the existing preload-only recovery schedule with a marker-specific guard.
        if not isinstance(steps, list) or len(steps) != 2 or any(
            name != label or duration != d or not np.array_equal(u, BASE)
            for (name, duration, u), (label, d, _) in zip(steps, schedule(recover=True))
        ):
            raise RuntimeError("Only preload recovery is permitted")
    if cycles is not None and rig.limit != cycles.cutoff:
        raise RuntimeError("Incompatible cycle or hardware limit")
    write, spin, refresh = rig.log, rig.spin, rig.refresh_command
    actual = BASE.copy()
    recent = []

    def log(e):
        now = time.monotonic()
        e["received_monotonic_s"] = now
        if e["kind"] == "sample":
            e["nominal"] = e["command"]
            e["command"] = actual.tolist()
            e["scale"] = guard.factor
            if hasattr(guard, "suspended"):
                e["targets_cleared"] = guard.suspended
                e["gap_count"] = guard.gap_count
            if cycles is not None:
                e["frame_age"] = now - guard.fresh
                e["return_only"] = guard.return_only
            e["motor_status"] = [list(s) for s in rig.controller.status()]
        write(e)
        if e["kind"] == "arm_poses":
            guard.update(e, now)
        if e["kind"] == "load_pause":
            raise RuntimeError("Interrupted load feedback")
        if e["kind"] == "sample":
            f = np.array(e["load"])
            if e["sequence_phase"] in ("baseline", "final"):
                if max(abs(f)) > 0.25:
                    raise RuntimeError("Preload overshoot")
                if e["sequence_phase"] == "baseline":
                    if max(abs(v[1]) for v in e["motor_status"]) > 650:
                        raise RuntimeError("Preload travel limit")
                    if e["t"] > 6 and min(f) < -0.03:
                        raise RuntimeError("No preload response")
                if recovery and max(abs(v[1]) for v in e["motor_status"]) > 280:
                    raise RuntimeError("Recovery travel limit")
            if cycles is not None and guard.return_only:
                if max(abs(f - BASE)) > 0.035 or max(abs(actual - BASE)) > 1e-6:
                    guard.settled_at = None
                elif guard.settled_at is None:
                    guard.settled_at = now
                elif now - guard.settled_at >= 2:
                    raise RuntimeError("Tracking warning, returned to verified preload")
                if now - guard.warning_time > 12:
                    raise RuntimeError("Preload unverified after tracking warning")
            recent.append((now, f))
            if len(recent) > 300:
                del recent[:100]

    rig.log = log
    rig.record_arm_bodies = True
    log(dict(kind="sync", utc_s=time.time(), order=list(ORDER)))
    start = time.monotonic()
    while True:
        spin(0.025)
        now = time.monotonic()
        if cycles is not None:
            guard.timing(now)
        if now - start > 50:
            raise RuntimeError("Preflight timeout")
        if (
            guard.fresh is None
            or now - guard.fresh > guard.qualification_gap
            or not rig.controller.ready()
        ):
            guard.stable = None
            continue
        f = np.array([s[0] for s in rig.controller.pid_status()])
        check_load(f, rig.limit, None, 0.0)
        if getattr(guard, "suspended", False):
            continue
        window = cycles.window if cycles is not None else 12
        if guard.stable is not None and now - guard.stable >= window and guard.n > 120:
            if recovery:
                if f.min() < 0.025 or f.max() > 0.60 or f.sum() > 1.95:
                    raise RuntimeError("Unexpected held load")
                actual[:] = f
            elif np.max(abs(f)) > 0.25:
                raise RuntimeError("Unexpected starting load")
            print("Preflight", guard.n, guard.origin[2], f, flush=True)
            guard.qualified = True
            break

    def guarded_spin(dt):
        spin(dt)
        if cycles is not None:
            guard.timing(time.monotonic())
        if time.monotonic() - guard.fresh > guard.recording_timeout:
            raise RuntimeError("Stale markers")

    rig.spin = guarded_spin
    log(dict(kind="schedule", steps=[(n, d, x.tolist()) for n, d, x in steps]))

    def send():
        if any(v is None for v in rig.targets):
            refresh()
            return
        dt = (
            0.01
            if rig.last_command is None
            else min(0.025, time.monotonic() - rig.last_command)
        )
        if recovery and rig.last_command is None:
            f = np.array([s[0] for s in rig.controller.pid_status()])
            if f.min() < 0.025 or f.max() > 0.60 or f.sum() > 1.95:
                raise RuntimeError("Recovery load check")
            actual[:] = f
        limit = (0.08 if recovery else 0.5) * dt
        desired = BASE + (rig.targets - BASE) * guard.factor
        if cycles is not None:
            desired = guard.constrain(time.monotonic(), actual, desired)
        # Limit increases on the slow protocol even on the first update after a pause.
        up = min(limit, getattr(guard, "rise_limit", 0.5)*dt)
        actual[:] += np.clip(desired - actual, -limit, up)
        rig.targets = actual.copy()
        refresh()

    rig.refresh_command = send

    def program():
        for phase, d, u in steps:
            yield phase, d, u
            if cycles is not None and phase == "final" and guard.return_only:
                raise RuntimeError("Tracking warning near end of run, check preload")
            if phase in ("baseline", "final") or phase.endswith(
                ("_observe", "_recover")
            ):
                values = np.array([f for t, f in recent if t >= recent[-1][0] - 1.95])
                if len(values) < 30 or np.max(abs(values - BASE)) > 0.035:
                    raise RuntimeError(f"Preload check failed after {phase}")
                if on_preload is not None and phase == "baseline":
                    on_preload(phase, time.monotonic())
                if phase in ("baseline", "final") or phase.endswith("_recover"):
                    print(phase, values.mean(0).round(4), flush=True)

    try:
        trial(rig, "history", sequence=program(), acquisition=guard if hasattr(guard, "suspended") else None)
    except (RuntimeError, KeyboardInterrupt):
        if cycles is not None and recent:
            log(
                dict(
                    kind="last_measured_before_stop",
                    load=recent[-1][1].tolist(),
                    sample_monotonic_s=recent[-1][0],
                    max_gap_s=guard.longest,
                )
            )
        raise
    finally:
        print("Last controller sample", rig.controller.status(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("preview", "collect", "recover"))
    ap.add_argument("--start", type=int, choices=range(1, 5), default=1)
    args = ap.parse_args()
    recovery = args.mode == "recover"
    steps = schedule(args.start, recovery)
    validate(steps)
    print(BLOCKS, len(steps), sum(d for _, d, _ in steps), flush=True)
    if args.mode == "preview":
        return
    sys.path.insert(0, str(ROOT / "research/plasticity-estimation/support"))
    from homing import run_on_hardware

    dest = Path.home() / "spirob_py_code/data/staging" / "history-transfer-20261216"
    dest.mkdir(parents=True, exist_ok=True)
    run_on_hardware(
        lambda rig: record(rig, steps, recovery),
        actions=np.stack([a for _, _, a in steps]) - 0.1,
        mode=f"transfer-{args.mode}-{args.start}",
        data=dest,
        config=ROOT / "pins.json",
        seed=0,
        force_cap=0.75,
    )


if __name__ == "__main__":
    main()
