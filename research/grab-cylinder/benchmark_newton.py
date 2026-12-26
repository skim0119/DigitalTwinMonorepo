"""Compare Newton with the dynamic C++ reference on opposite cylinder wraps."""

import argparse
from dataclasses import replace
import json

import numpy as np
import warp as wp
import plant
import policy
from opposite import case, PLANS
from target import sample
from environment import colliders
from simulation import build_simulation
from spirob.config import load_config
from spirob.paths import CONFIGS


def compare(robot, target, sign, contact):
    steps, _ = policy.schedule(PLANS[sign], unwind=True)
    commands = policy.inputs(steps, policy.MOTOR, 240)
    ref = plant.Arm(target, stiffness=20000 if contact else 0)
    baseline, _ = ref.advance(commands, stride=4)
    robot.reset()
    predicted = np.empty_like(baseline)
    for pose, row in zip(predicted, commands[3::4], strict=True):
        robot.integrate(row[plant.GUIDES], 1 / 60)
        pose[:] = robot.ends
    error = np.linalg.norm(predicted[:, :, :3] - baseline[:, :, :3], axis=2) * 1000
    rms = float(np.sqrt(np.mean(error**2)))
    tip = float(np.percentile(error[:, -1], 95))
    result = dict(sign=sign, contact=contact, rms_mm=rms, tip_p95_mm=tip)
    passed = rms <= 5 and tip <= 10
    if contact:
        frames = []
        for name, poses in (("cpp", baseline), ("newton", predicted)):
            gap = ref.surface(poses)[:, :, 6].min(axis=1) * 1000
            hits = np.flatnonzero(gap <= 0)
            interval = [int(hits[0]), int(hits[-1])] if hits.size else None
            result[name] = dict(contact_frames=interval, min_gap_mm=float(gap.min()))
            frames.append(interval)
        passed &= bool(
            all(frames)
            and np.max(np.abs(np.diff(frames, axis=0))) <= 3
            and gap.min() >= -0.6
            and gap[-1] > 0
        )
    return dict(**result, radius_mm=target.radius_mm, passed=bool(passed))


def horizontal():
    return replace(sample(47), radius_mm=20, height_mm=180, rotation_deg=(90, 0, 65))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = load_config(CONFIGS / "newton-vfp.json")
    cfg["solver"]["device"] = args.device
    passed = True
    for target, contact in ((case(), False), (case(), True), (horizontal(), True)):
        robot = build_simulation(
            cfg, scene_objects=colliders([target]) if contact else ()
        )
        for sign in PLANS:
            result = compare(robot, target, sign, contact)
            print(json.dumps(result, allow_nan=False), flush=True)
            passed &= result["passed"]
    return 0 if passed else 1


if __name__ == "__main__":
    # Forward replay only. The generated backward tile exceeds RTX 3060 shared memory.
    wp.config.enable_backward = False
    raise SystemExit(main())
