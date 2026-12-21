"""Six-tendon retune cycles. Preview by default. Check never opens a motor device."""

import argparse
import sys
import time
from pathlib import Path
import numpy as np
from experiment.history_transfer import BASE, BODIES, Guard, record
from experiment.retune import ROOT, program

PEAK = 2.5
CUTOFF = 3.0
WINDOW = 40.0
SOFT = 0.215
HARD = 0.235


def schedule():
    steps = list(program("cycles"))
    steps[0] = ("baseline", *steps[0][1:])
    previous = BASE
    for _, duration, point in steps:
        if (
            duration <= 0
            or point.shape != (6,)
            or not np.isfinite(point).all()
            or point.min() < 0.1
            or point.max() > PEAK
            or np.count_nonzero((previous > 0.1) | (point > 0.1)) > 1
            or np.max(abs(point - previous)) / duration > 0.5
        ):
            raise ValueError("Invalid cycle")
        previous = point
    if not np.array_equal(previous, BASE):
        raise ValueError("Missing final preload")
    return steps


class CycleGuard(Guard):
    """Qualify one uninterrupted window. No resetting and retrying bad windows."""

    cutoff = CUTOFF
    window = WINDOW

    def __init__(self):
        super().__init__()
        self.longest = 0.0
        self.last_sent_frame = 0
        self.warning_time = None
        self.return_only = False
        self.settled_at = None

    def timing(self, now, stamp=None):
        if self.previous is None:
            return
        gap = now - self.fresh
        if stamp is not None:
            if stamp <= self.previous[1]:
                raise RuntimeError("Non-increasing pose timestamp")
            gap = max(gap, (stamp - self.previous[1]) * 1e-9)
        self.longest = max(self.longest, gap)
        if gap < 0 or gap >= HARD:
            raise RuntimeError(f"Tracking timeout {gap:.4f} s")
        if gap >= SOFT:
            if not self.qualified:
                raise RuntimeError(f"Tracking not qualified ({gap:.4f} s)")
            if not self.return_only:
                self.warning_time = now
            self.return_only = True

    def update(self, entry, now):
        if any(
            sum(row["name"] == name for row in entry["bodies"]) != 1 for name in self.markers
        ):
            raise RuntimeError("Missing or duplicate marker")
        self.timing(now, entry["stamp"])
        super().update(entry, now)

    def constrain(self, now, actual, desired):
        self.timing(now)
        if not self.qualified or self.fresh is None:
            raise RuntimeError("Unqualified tracking")
        # Renew the same setpoint during a dropout. Never advance an increasing
        # setpoint twice on one observation or accumulate missed ramp increments.
        if self.return_only:
            return BASE.copy()
        # Never start a second tendon while a previous command is ramping down.
        if np.count_nonzero((actual > 0.100001) | (desired > 0.100001)) > 1:
            return BASE.copy()
        if self.n == self.last_sent_frame or now - self.fresh > 0.045:
            return np.minimum(actual, desired)
        self.last_sent_frame = self.n
        return desired


def passive():
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from motion_capture_tracking_interfaces.msg import NamedPoseArray

    guard = CycleGuard()

    def callback(msg):
        rows = []
        for b in msg.poses:
            if b.name in BODIES:
                p, q = b.pose.position, b.pose.orientation
                rows.append(
                    dict(
                        name=b.name,
                        position_m=[p.x, p.y, p.z],
                        quaternion_xyzw=[q.x, q.y, q.z, q.w],
                    )
                )
        stamp = msg.header.stamp
        guard.update(
            dict(bodies=rows, stamp=stamp.sec * 10**9 + stamp.nanosec), time.monotonic()
        )

    rclpy.init()
    node = rclpy.create_node("cycles_receive_only")
    try:
        node.create_subscription(
            NamedPoseArray,
            "/poses",
            callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
        )
        start = time.monotonic()
        while True:
            rclpy.spin_once(node, timeout_sec=0.01)
            now = time.monotonic()
            guard.timing(now)
            if (
                guard.stable is not None
                and now - guard.stable >= WINDOW
                and guard.n > 120
            ):
                print(
                    "Tracking window passed. Loads and motor controller were not tested."
                )
                return
            if now - start > 50:
                raise RuntimeError("Missing stable four-body stream")
    finally:
        print(f"{guard.n} fresh frames, maximum gap {guard.longest:.4f} s")
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("preview", "check", "collect"), nargs="?", default="preview"
    )
    args = parser.parse_args()
    steps = schedule()
    print(
        f"{sum(d for _, d, _ in steps)} s nominal, {PEAK} kgf peak, {CUTOFF} kgf cutoff, four markers",
        flush=True,
    )
    if args.mode == "preview":
        return
    if args.mode == "check":
        try:
            return passive()
        except RuntimeError as exc:
            raise SystemExit(f"Tracking check failed: {exc}") from exc
    sys.path.insert(0, str(ROOT / "research/plasticity-estimation/support"))
    from homing import run_on_hardware

    dest = Path.home() / "spirob_py_code/data/staging" / "guarded-cycles"
    dest.mkdir(parents=True, exist_ok=True)
    run_on_hardware(
        lambda rig: record(rig, steps, False, cycles=CycleGuard()),
        actions=np.stack([p - BASE for _, _, p in steps]),
        mode="guarded-cycles",
        data=dest,
        config=ROOT / "pins.json",
        seed=0,
        force_cap=CUTOFF,
    )


if __name__ == "__main__":
    main()
