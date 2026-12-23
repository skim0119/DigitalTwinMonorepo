"""Alternating grasps without material resets, and a matched test of resting shapes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from time import perf_counter

import numpy as np
from opposite import case, PLANS
from plant import Arm
from policy import MOTOR, rollout
from rest import GRASP_FRAMES, Move, assess, idle, pulse, rest_info, solve
from target import ROOT, scene_data

WAIT = idle(2)
RATES = (240, 480, 960)


def choose(arms, rest, sign, pool):
    start = perf_counter()
    best, margin, candidates = None, 180, 0
    for seed in (8, 37, 229):
        result = solve(arms, rest, sign, pool, seed=seed)
        candidates += result["candidates"] if result else 64 * 6
        if result:
            turn = min(r["min_abs_turn_deg"] for r in result["checks"].values())
            if turn > margin:
                best, margin = dict(**result, seed=seed), turn
            if margin >= 190:
                break
    if best:
        best.update(planning_s=perf_counter() - start, candidates=candidates)
    return best


def replay(target, series, motor=MOTOR):
    """Independently integrate one uninterrupted motor timeline for Viser."""
    parts = [WAIT]
    events = []
    cursor = len(WAIT)
    for record in series:
        move = Move(**record["move"])
        steps = move.commands()
        stop = cursor + len(steps)
        events.append(
            dict(
                start=cursor, grip=stop - GRASP_FRAMES, stop=stop, winding=move.winding
            )
        )
        parts.extend([steps, WAIT])
        cursor = stop + len(WAIT)
    arm = Arm(target)
    sim = rollout(arm, np.vstack(parts), motor)
    for event in events:
        report = assess(
            target, sim, arm.hz, event["winding"], event["start"], event["stop"]
        )
        if not report["success"]:
            raise RuntimeError(f"Continuous replay failed at frame {event['start']}")
        event["report"] = report
    return events, sim


def series(target, first, count, pool):
    arms = [Arm(target, hz=hz) for hz in RATES]
    history = WAIT
    records = []
    for i in range(count):
        sign = first * (-1) ** i
        # Advance each independent solver once through the last chosen move.
        # Each interval finishes with two seconds of zero motor commands.
        states = [rest_info(rollout(arm, history), arm.hz) for arm in arms]
        result = choose(arms, states[0], sign, pool)
        if not result:
            print(
                f"Stopped before cycle {i + 1}. No verified {sign:+d} wrap.", flush=True
            )
            return records, dict(
                rest=states[0], winding=sign, reason="search exhausted"
            )
        records.append(dict(rest=states[0], **result))
        move = Move(**result["move"])
        history = np.vstack((move.commands(), WAIT))
        arc = [
            round(sign * r["min_abs_turn_deg"], 1) for r in result["checks"].values()
        ]
        print(
            f"Cycle {i + 1}  {arc} degrees   planning {result['planning_s']:.2f} s",
            flush=True,
        )
    for arm in arms:
        rest_info(rollout(arm, history), arm.hz)
    return records, None


def histories():
    yield "unbent", WAIT
    for pause in (2, 30):
        for sign, vectors in PLANS.items():
            yield (
                f"release_{sign}_{pause}",
                np.vstack((Move(sign, vectors).commands(), idle(pause))),
            )
    for magnitude in (20, 40):
        for angle in range(0, 360, 45):
            yield f"bend_{magnitude}_{angle}", pulse(magnitude, angle, 0.5, settle=2)
    rng = np.random.default_rng(20261223)
    for i in range(8):
        first, second = rng.uniform([10, 0, 0.25], [40, 360, 0.75], size=(2, 3))
        yield f"double_{i}", np.vstack((pulse(*first), pulse(*second, settle=8)))


def benchmark(target, out, pool):
    cases = dict(histories())
    np.savez_compressed(out / "histories.npz", **cases)
    rows = []
    for name, history in cases.items():
        arm = Arm(target)
        sim = rollout(arm, history)
        try:
            rest = rest_info(sim, arm.hz)
        except ValueError as e:
            rows.extend(dict(name=name, sign=s, rejected=str(e)) for s in PLANS)
            continue
        for sign, vectors in PLANS.items():
            direct = Move(sign, vectors)
            reference = assess(
                target, rollout(arm.fork(), direct.commands()), arm.hz, sign
            )
            result = choose([arm], rest, sign, pool)
            rows.append(
                dict(name=name, sign=sign, rest=rest, direct=reference, planned=result)
            )
            print(
                f"{name} {sign:+d}  fixed {reference['success']}  planned {bool(result)}",
                flush=True,
            )
    (out / "benchmark.json").write_text(json.dumps(rows, indent=2))
    valid = [r for r in rows if "rejected" not in r]
    fixed = sum(r["direct"]["success"] for r in valid)
    planned = sum(bool(r["planned"]) for r in valid)
    print(
        f"{len(rows)} requests, {len(valid)} admitted, {fixed} fixed and {planned} planned successes"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cycles", type=int, default=4, help="Grasps in each continuous run"
    )
    parser.add_argument(
        "--benchmark", action="store_true", help="Also check 29 starting histories"
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("Choose at least one grasp")
    out = (
        ROOT
        / "data/grab-cylinder"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    target = case()
    (out / "scene.json").write_text(json.dumps(scene_data([target]), indent=2))
    archive = dict(
        comparison="continuous", cycles=args.cycles, examples=[], series=[], stopped=[]
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for first in (-1, 1):
            records, stopped = series(target, first, args.cycles, pool)
            idx = len(archive["series"])
            archive["series"].append(records)
            archive["stopped"].append(stopped)
            if records:
                events, sim = replay(target, records)
                np.savez_compressed(out / f"continuous-{idx}.npz", **sim)
                if not stopped:
                    archive["examples"].append(idx)
            (out / "archive.json").write_text(json.dumps(archive, indent=2))
        if args.benchmark:
            benchmark(target, out, pool)
    if any(archive["stopped"]):
        raise SystemExit("At least one series stopped early. See archive.json.")


if __name__ == "__main__":
    main()
