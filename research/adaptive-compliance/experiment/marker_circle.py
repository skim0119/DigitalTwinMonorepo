"""Run the existing force-controlled circle with position-only tip feedback."""

from pathlib import Path
import sys
import time
import numpy as np
from progress_pi import trial, PRELOAD, CAP
from single_tip import Marker, RigidTip


def track(rig, gain, *, allow_slip=False, kalman=False, run_trial=trial, rigid_tip=False):
    original_spin, original_log = rig.spin, rig.log
    # The single-marker node replaces the normal rig subscriber during tracking.
    source = RigidTip if rigid_tip else Marker
    marker = source(allow_slip=allow_slip, kalman=kalman, mocap_log=original_log)
    acquired = None
    completed = 0
    start = time.monotonic()

    last_feedback = None

    def spin(timeout):
        nonlocal last_feedback
        sample = marker.poll()
        if sample is not None:
            rig.stamp, rig.base_quat, rig.pose = sample
            last_feedback = marker.last
        # RigidTip.poll withholds the pose until five frames qualify. A lone
        # startup frame is not a pose. Never enter a trial during this warmup.
        warming = rigid_tip and last_feedback is None
        # A gap before the first qualified pose leaves the filter stuck
        # comparing every later frame to the same expired timestamp.
        if (warming and kalman and marker.last is not None
                and time.monotonic() - marker.last > 0.25):
            from tip_filter import TipFilter
            marker.filter = TipFilter()
            marker.samples = 0
            marker.history.clear()
            marker.observations.clear()
            marker.last = None
        if not warming and marker.last is not None and time.monotonic() - marker.last > 0.25:
            raise RuntimeError(f"Single marker lost {dict(marker.stats)}")

    def record(row):
        nonlocal acquired, completed
        if row["kind"] == "sample":
            if kalman:
                row["tip_observations"] = list(marker.observations)
                marker.observations.clear()
                row["pose_age_s"] = time.monotonic() - last_feedback
            row["base_xyzw"] = rig.base_quat.tolist()
            if marker.last_jump is not None:
                row["latest_jump"] = marker.last_jump
            if marker.jump_log:
                row["jump_candidates"] = list(marker.jump_log)
                marker.jump_log.clear()
            row["marker_stats"] = dict(marker.stats)
        original_log(row)
        if row["kind"] == "sample":
            if row["acquired"] and acquired is None:
                acquired = time.monotonic()
            if row["laps"] > completed:
                completed = row["laps"]
                acquired = time.monotonic()
            if acquired is None and time.monotonic() - start > 60:
                raise RuntimeError("Acquisition deadline")
            if (
                acquired is not None
                and time.monotonic() - acquired > 80
            ):
                raise RuntimeError("Lap deadline")

    try:
        rig.spin, rig.log = spin, record
        rig.log(
            dict(
                kind="position_source",
                topic="/poses" if rigid_tip else "/spirob_natnet/pointCloud",
                body="arm_tip" if rigid_tip else None,
                orientation_measured=False,
                allow_slip=allow_slip,
                kalman=kalman,
                frame="world_minus_base",
            )
        )
        if rigid_tip:
            deadline = time.monotonic() + 4.
            while last_feedback is None:
                spin(0.025)
                if time.monotonic() >= deadline:
                    raise RuntimeError("Rigid tip startup timeout")
        run_trial(rig, gain, laps=1)
    finally:
        rig.spin, rig.log = original_spin, original_log
        marker.node.destroy_node()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gain", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--kalman", action="store_true")
    parser.add_argument("--run-clear", action="store_true", required=True)
    args = parser.parse_args()
    gain = np.load(args.gain, allow_pickle=False)
    if gain.shape != (3, 6) or not np.isfinite(gain).all():
        parser.error("Invalid calibration")
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "research/adaptive-compliance/support"))
    from homing import run_on_hardware

    args.data.mkdir(exist_ok=True, parents=True)
    run_on_hardware(
        lambda rig: track(rig, gain, kalman=args.kalman),
        actions=np.full((1, 6), CAP - PRELOAD),
        mode="marker-circle-clear",
        data=args.data,
        config=root / "pins.json",
        seed=0,
        force_cap=2.05,
    )
