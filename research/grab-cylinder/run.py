"""Validate the milestone, or plan for a new scene. All outputs stay under data/."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import numpy as np
from target import ROOT, sample, read_target
from environment import scene_data
from policy import DEMO, PROFILE_DEMO, SLOW, run, summary, search, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene", help="Version 1 twin scene containing one fixed cylinder"
    )
    parser.add_argument(
        "--seed", type=int, default=47, help="Seed for the sampled scene"
    )
    parser.add_argument(
        "--radius-mm", type=float, help="Change the cylinder radius and replan"
    )
    parser.add_argument(
        "--search", action="store_true", help="Replan even for the reference case"
    )
    parser.add_argument(
        "--slow", action="store_true", help="Use the separately planned 26 s sequence"
    )
    parser.add_argument(
        "--fit", choices=["vfp", "transmission", "profile"], default="vfp"
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    target = read_target(args.scene) if args.scene else sample(args.seed)
    if args.radius_mm is not None:
        try:
            target = replace(target, radius_mm=args.radius_mm)
        except ValueError as exc:
            parser.error(str(exc))
    plan = SLOW if args.slow else PROFILE_DEMO if args.fit == "profile" else DEMO
    if args.search or target != sample(47) or (args.slow and args.fit != "vfp"):
        plan = search(target, workers=args.workers, slow=args.slow, fit=args.fit)
    out = (
        ROOT
        / "data/grab-cylinder"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    out.mkdir(parents=True, exist_ok=False)
    reports = {}
    for hz in (240, 480, 960):
        sim = run(target, plan, hz=hz, slow=args.slow, fit=args.fit)
        reports[str(hz)] = summary(sim, args.slow)
        if hz == 240:
            np.savez_compressed(out / "trace.npz", **sim)
    result = dict(
        fit=args.fit,
        slow=args.slow,
        vectors=plan.tolist(),
        reports=reports,
        passed=all(map(passed, reports.values())),
    )
    (out / "scene.json").write_text(json.dumps(scene_data([target]), indent=2))
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(out)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit("The verification gate failed.")


if __name__ == "__main__":
    main()
