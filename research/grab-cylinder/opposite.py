"""Verify the two opposite wraps on a shared fixed cylinder. No data sweep."""

from datetime import datetime, timezone
import json

import numpy as np
from policy import run
from target import Asset, ROOT, scene_data
from task import encode, decode, evaluate, transitions


def case():
    # The axis leans away from the hanging arm. The off-axis center gives
    # two different paths into contact while leaving the start pose clear.
    return Asset(
        "cylinder",
        "Cylinder",
        position_mm=(50, 55, -100),
        rotation_deg=(0, 20, 40),
        radius_mm=10,
        height_mm=170,
    )


# Selected from a search over target orientation, lateral offset and the
# three approach vectors. These are simulated bend vectors in N and degrees.
PLANS = {
    1: [[5, 15], [19, 20], [43, 71], [24, 225]],
    -1: [[7, 95], [17, 83], [48, 26], [24, 225]],
}


def verify(target, sign, action):
    checks = []
    nominal = None
    for hz in (240, 480, 960):
        sim = run(target, decode(action), hz=hz, unwind=True)
        result = evaluate(target, sim, hz)
        if not result["success"] or result["winding"] != sign:
            raise RuntimeError(f"Failed {sign:+d} winding at {hz} Hz: {result}")
        if hz == 240:
            nominal = sim
        checks.append(result)
    return nominal, checks


def main():
    target = case()
    out = (
        ROOT
        / "data/grab-cylinder"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    (out / "scene.json").write_text(json.dumps(scene_data([target]), indent=2))
    records, actions, states, rewards = [], [], [], []
    for i, (sign, vectors) in enumerate(PLANS.items()):
        action = encode(vectors)
        sim, (report, *checks) = verify(target, sign, action)
        obs, reward = transitions(target, sim, report)
        records.append(dict(**report, id=i, vectors=vectors, checks=checks))
        actions.append(action)
        states.append(obs)
        rewards.append(reward)
        np.savez_compressed(out / f"trial-{i}.npz", **sim)
        print(
            f"Trial {i}  {sign * report['min_abs_turn_deg']:+.1f} degrees  "
            f"{report['release_gap_mm']:.1f} mm clear",
            flush=True,
        )
    np.savez_compressed(
        out / "episodes.npz",
        observations=states,
        actions=actions,
        rewards=rewards,
        success=[r["success"] for r in records],
        zone=[r["zone"] for r in records],
        guide=[r["guide"] for r in records],
        winding=[r["winding"] for r in records],
        elite=[True, True],
    )
    (out / "archive.json").write_text(
        json.dumps(
            dict(examples=[0, 1], winners=records, comparison="winding", unwind=True),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
