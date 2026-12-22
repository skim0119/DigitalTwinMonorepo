"""Single-tendon characterization with base, ring 7 and penultimate tip. Defaults to offline plan."""

import argparse
from collections import deque
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from experiment.history_transfer import BASE, record, target
from experiment.range_l2 import ThreeMarkerGuard
from experiment.retune import ROOT

PEAK = 2.5
MOTOR = 1  # controller index, before the simulation channel permutation


# Opposing pairs in native controller order.
ALL = (3, 1, 5, 0, 4, 2)


def schedule(repeats=1, motors=(MOTOR,)):
    if motors not in ((MOTOR,), ALL) or (motors == ALL and repeats != 1):
        raise ValueError("Unsupported sequence")
    if repeats not in (1, 5):
        raise ValueError("Expected one or five pulls")
    steps = [("baseline", 12, BASE)]
    for i in range(repeats):
        for m in motors:
            prefix = (f"r{i + 1}_" if repeats > 1 else "") + f"m{m}_"
            peak = target(m, PEAK)
            for tag, seconds, u in (
                ("rise", 8, peak),
                ("hold", 4, peak),
                ("fall", 8, BASE),
                ("recover", 15, BASE),
            ):
                steps.append((prefix + tag, seconds, u))
    return steps + [("final", 6, BASE)]


class LargeGuard(ThreeMarkerGuard):
    cutoff = 2.75
    previous_rotation = None
    travel_warning_mm = 615
    travel_stop_mm = 660

    def __init__(self):
        super().__init__()
        self.rest = deque()
        self.preloaded_tip = None

    def set_reference(self, now):
        if (
            len(self.rest) < 30
            or now - self.rest[-1][0] > 0.045
            or self.rest[-1][0] - self.rest[0][0] < 1.8
        ):
            raise RuntimeError("Incomplete resting pose window")
        poses = np.stack([p for _, p in self.rest])
        center = np.median(poses, axis=0)
        if np.max(np.linalg.norm(poses - center, axis=2)) > 5:
            raise RuntimeError("Pose still moving at preload")
        self.preloaded_tip = center[1]
        return center

    def update(self, entry, now):
        if any(b["name"] == "arm_L1" for b in entry["bodies"]):
            raise RuntimeError("Unexpected L1 cluster")
        super().update(entry, now)
        if self.qualified and self.fresh == now:
            self.rest.append((now, self.points))
            while self.rest and self.rest[0][0] < now - 1.95:
                self.rest.popleft()
        if self.return_only and self.warning_time is None:
            self.warning_time = now

    def geometry(self, a):
        # Qualify a stable curved start by chord length, radius and drift.
        # Use the same absolute workspace checks before and during loading.
        if not self.qualified:
            base = Rotation.from_quat(a[0, 3:]).inv()
            tip = base.apply(1000 * (a[2, :3] - a[0, :3]))
            spans = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1) * 1000
            current = Rotation.from_quat(a[:2, 3:]).inv() * Rotation.from_quat(a[2, 3:])
            if self.origin is None:
                self.origin = tip, current, spans
            start, angles, initial_spans = self.origin
            if (
                (
                    self.motors != ALL
                    and (
                        np.linalg.norm(tip) < 235
                        or np.linalg.norm(tip[:2]) > 75
                        or tip[2] > -np.sqrt(235**2 - 75**2)
                        or (spans < [115, 110]).any()
                    )
                )
                or np.linalg.norm(tip - start) > 5
                or np.max(abs(initial_spans - spans)) > 2
                or np.degrees((angles.inv() * current).magnitude()).max() > 12
            ):
                raise RuntimeError("Unstable or out-of-range initial shape")
        r = Rotation.from_quat(a[:, 3:])
        rel = r[0].inv() * r[1:]
        if self.previous_rotation is not None:
            delta = self.previous_rotation.inv() * rel
            if np.degrees(delta.magnitude()).max() > 25:
                raise RuntimeError("Abrupt marker rotation")
        self.previous_rotation = rel

        mid, tip = r[0].inv().apply(1000 * (a[1:, :3] - a[0, :3]))
        self.points = np.stack([mid, tip])
        reference = self.origin[0] if self.preloaded_tip is None else self.preloaded_tip
        distal = tip - mid
        bend = np.degrees(
            np.arctan2(np.linalg.norm(np.cross(mid, distal)), mid @ distal)
        )
        # Signed distances to hard stops in mm, except chord bend in degrees.
        # Entering a warning margin latches a slew-limited return to preload.
        proximal = np.linalg.norm(mid)
        span = np.linalg.norm(distal)
        margins = {
            "proximal short": (proximal - 110, 5),
            "proximal long": (136 - proximal, 1.5),
            "distal short": (span - 75, 10),
            "distal long": (150 - span, 5),
            "travel": (
                self.travel_stop_mm - np.linalg.norm(tip - reference),
                self.travel_stop_mm - self.travel_warning_mm,
            ),
            # Project the initial two chord lengths down the fixed base axis.
            "straight reference": (
                220 - np.linalg.norm(tip + [0, 0, sum(self.origin[2])]),
                15,
            ),
            "radius": (165 - np.linalg.norm(tip[:2]), 15),
            "height": (-85 - tip[2], 15),
            "bend": (100 - bend, 10),
        }
        for name, (remaining, warning) in margins.items():
            if remaining <= 0:
                raise RuntimeError(f"Large motion limit {name}, tip mm {tip}")
            if remaining <= warning and not self.return_only:
                if not self.qualified:
                    raise RuntimeError(f"Initial pose near {name} limit")
                print(f"Returning to preload near {name} limit", flush=True)
                self.return_only = True

    motor = MOTOR
    motors = (MOTOR,)

    def constrain(self, now, actual, desired):
        active = np.flatnonzero(desired > 0.1 + 1e-12)
        if len(active) == 1 and active[0] in self.motors:
            if active[0] != self.motor and np.any(actual > 0.100001):
                raise RuntimeError("Previous command still active")
            self.motor = int(active[0])
        if (
            not np.isfinite(desired).all()
            or desired[self.motor] > PEAK + 1e-12
            or np.any(abs(np.delete(desired, self.motor) - 0.1) > 1e-12)
            or desired.min() < 0.1 - 1e-12
        ):
            raise RuntimeError("Unexpected large-pull target")
        return super().constrain(now, actual, np.clip(desired, 0.1, PEAK))


def collect(rig, repeats=1, motors=(MOTOR,)):
    guard = LargeGuard()
    guard.motors = motors
    guard.motor = motors[0]
    rig.log(
        dict(
            kind="marker_layout",
            names=list(guard.markers),
            rings=[7, 19],
            study="large-l2-all" if motors == ALL else "large-l2-m1",
            motor_order=list(motors),
            cutoff_kgf=guard.cutoff,
        )
    )
    write = rig.log

    def record_reference(phase, now):
        if motors == ALL and not guard.return_only:
            points = guard.set_reference(now)
            write(
                dict(
                    kind="preload_reference",
                    after=phase,
                    received_monotonic_s=now,
                    base_frame_mm=points.tolist(),
                )
            )
            print("Preload tip mm", points[1].round(1), flush=True)

    def checked_log(entry):
        write(entry)
        if entry["kind"] == "sample":
            loads = np.array(entry["load"])
            if np.max(abs(np.delete(loads, guard.motor))) >= 0.25:
                raise RuntimeError("Unexpected passive tendon load")
            if loads[guard.motor] >= 2.60 and not guard.return_only:
                guard.warning_time = entry["received_monotonic_s"]
                guard.return_only = True

    rig.log = checked_log
    try:
        record(
            rig,
            schedule(repeats, motors),
            False,
            cycles=guard,
            on_preload=record_reference,
        )
    finally:
        rig.log = write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["plan", "collect"], default="plan")
    parser.add_argument(
        "--verified-working-kgf",
        type=float,
        help="Verified working limit of the weakest loaded component",
    )
    parser.add_argument(
        "--workspace-checked",
        action="store_true",
        help="Full swept volume and self-clearance checked on the rig",
    )
    parser.add_argument("--repeats", type=int, choices=[1, 5], default=1)
    parser.add_argument(
        "--all-motors",
        action="store_true",
        help="One pull per tendon with preload recovery between pulls",
    )
    args = parser.parse_args()
    motors = ALL if args.all_motors else (MOTOR,)
    mode = "large-l2-all" if args.all_motors else "large-l2-m1"
    steps = schedule(args.repeats, motors)
    print(f"Qualification {LargeGuard.window:g} s, trip {LargeGuard.cutoff:g} kgf")
    for phase, seconds, forces in steps:
        print(phase, seconds, *forces)
    if args.mode == "plan":
        return
    limit = args.verified_working_kgf
    if not (
        args.workspace_checked
        and limit is not None
        and np.isfinite(limit)
        and limit > LargeGuard.cutoff
    ):
        parser.error("Check workspace and verify working limit above the force trip")
    sys.path[:0] = [
        str(Path(__file__).resolve().parents[1] / "support"),
        str(ROOT / "stream-mocap"),
    ]
    from homing import run_on_hardware

    session = datetime.now(timezone.utc).strftime(mode + "-%Y%m%dT%H%M%S%fZ")
    dest = Path.home() / "spirob_py_code/data/staging" / session
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    run_on_hardware(
        lambda rig: collect(rig, args.repeats, motors),
        actions=np.stack([u - BASE for _, _, u in steps]),
        mode=mode,
        data=dest,
        config=ROOT / "pins.json",
        seed=0,
        force_cap=LargeGuard.cutoff,
        protocol_ceiling=LargeGuard.cutoff,
    )


if __name__ == "__main__":
    main()
