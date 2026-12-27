"""Generate a reproducible cylinder study or summarize offline_pool JSONL logs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from offline_pool import dumps, initial_clearance, twin


ELEVATIONS = (-90, -75, -60, -45, -30, -15, 0, 15, 30, 45, 60, 74, 76, 90)
DEPTHS = {20: (105, 135), 40: (83, 111), 60: (70, 94)}


def grid():
    """Sample both sides, eight bearings and two clearances. Units are mm."""
    cases = []
    for radius, depths in DEPTHS.items():
        for k, elevation in enumerate(ELEVATIONS):
            for variant, depth in enumerate(depths):
                # Keep 74 and 76 degrees paired around the route transition.
                i = k - int(elevation >= 76)
                azimuth = ((i*5 + 3*variant) % 8)*45 - 180
                a = np.deg2rad(azimuth)
                along = np.array([np.cos(a), np.sin(a), 0])
                across = np.cross([0, 0, 1], along)
                clearance = (31, 43)[variant]
                offset = (0, -22)[variant]
                side = 1 if (i+variant) % 2 == 0 else -1
                center = (offset*along + side*(radius+clearance)*across - [0, 0, depth])
                for sign in (-1, 1):
                    cases.append(dict(id=f"r{radius}_e{elevation}_t{variant}_s{sign}",
                                      radius=radius, center=center.round(6).tolist(),
                                      elevation=elevation, azimuth=azimuth,
                                      goal=[sign, 0, 90], screen=True, variant=variant))
    return cases


def controls():
    """Diagnostics around promising bends. Never pool with the grid."""
    cases = []
    # The near-horizontal cases target the station and pitch seen in exploratory
    # rollouts. The steep cases probe lateral entry and the 75-degree transition.
    for elevation in (-12, 0, 12):
        for reach, depth in ((51, 105), (56, 95), (53, 99)):
            a = np.deg2rad(-120)
            center = [-reach*np.sin(a), reach*np.cos(a), -depth]
            cases.append(dict(id=f"bend_{elevation}_{reach}", radius=20, center=center,
                              elevation=elevation, azimuth=-120, goal=[1, -15, 95],
                              screen=True, variant="counterbend"))
    for elevation in (74, 76, 90):
        for reach in (51, 56):
            cases.append(dict(id=f"side_{elevation}_{reach}", radius=20,
                              center=[0, reach, -138], elevation=elevation, azimuth=0,
                              goal=[1, -20, 115], screen=True, variant="lateral"))
    # Two development poses and four nearby translations on the opposite side.
    for x, reach, depth in ((0, 56, 110), (0, 59, 115), (0, 55, 111), (0, 58, 113),
                            (-3, 57, 114), (3, 57, 114)):
        cases.append(dict(id=f"unwind_{x}_{reach}_{depth}", radius=20,
                          center=[x, -reach, -depth], elevation=90, azimuth=0,
                          goal=[1, -15, 105], screen=True, variant="unwind"))
    for radius in (40, 60):
        for clearance, depth in ((22, 55), (23, 54), (24, 56), (23, 58)):
            reach = radius+clearance
            a = np.deg2rad(-120)
            cases.append(dict(id=f"near_{radius}_{reach}_{depth}", radius=radius,
                              center=[-reach*np.sin(a), reach*np.cos(a), -depth],
                              azimuth=-120, elevation=0, goal=[1, 0, 90],
                              screen=True, variant="near"))
    return cases


def from_plan(path):
    """Use only cylinder placement. No recorded motion or feedback is replayed."""
    job = json.loads(path.read_text())
    import rig
    geom = job["geometry"]
    x, y, z = geom["axis"]
    return [dict(id=f"{job['session']}_s{sign}", radius=rig.radius(job["config"]["cylinder"]),
                 center=geom["center_mm"], azimuth=np.degrees(np.arctan2(y, x)),
                 elevation=np.degrees(np.arctan2(z, np.hypot(x, y))),
                 goal=[sign, 0, 90], screen=True, variant="recorded") for sign in (-1, 1)]


def check(cases, *, skip_blocked=False):
    """Reject initial guard obstructions before spending any simulation budget."""
    if len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Duplicate study case")
    clear = []
    for case in cases:
        try:
            initial_clearance(case)
        except ValueError as exc:
            if not skip_blocked or case["variant"] == "recorded":
                raise ValueError(f"{case['id']}: {exc}") from exc
            print(f"Excluded {case['id']} at rest. {exc}")
        else:
            clear.append(case)
    if not clear:
        raise ValueError("No initially clear placements")
    return clear


def records(folder, partial=False):
    found = {}
    version = None
    for path in sorted(folder.glob("*.jsonl")):
        events = [json.loads(line) for line in path.read_text().splitlines()]
        if not events or (not partial and events[-1]["event"] != "done"):
            raise ValueError(f"Incomplete {path}")
        request = events[0]
        if version is not None and version != request["version"]:
            raise ValueError(f"Mixed planner versions in {folder}")
        version = request["version"]
        expected = {c["id"]: c for wave in request["waves"] for c in wave["cases"]}
        for row in events:
            if row["event"] != "plan":
                continue
            key = row["case"]["id"]
            if key in found or expected.pop(key, None) != row["case"]:
                raise ValueError(f"Duplicate or mismatched case {key}")
            row["shared"] = request["shared"]
            found[key] = row
        if expected and not partial:
            raise ValueError(f"Missing {len(expected)} cases from {path}")
    if not found:
        raise ValueError("No completed cases")
    return found


def free_cases(cases):
    """One independently schedulable job for each winding of each placement."""
    placements = {}
    for c in cases:
        item = dict(c)
        item.pop("goal", None)
        item.pop("sign", None)
        name = item.pop("id")
        if name.endswith(("_s1", "_s-1")):
            name = name.rsplit("_s", 1)[0]
        item["algorithm"] = "rrt_free"
        if placements.setdefault(name, item) != item:
            raise ValueError(f"Inconsistent placement {name}")
    return [dict(c, placement=name, id=f"{name}_s{sign}", sign=sign)
            for name, c in placements.items() for sign in (-1, 1)]


def free_summary(rows, partial=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["case"]["placement"]].append(row)
    counts = defaultdict(lambda: np.zeros(5, dtype=int))
    for name, pair in groups.items():
        if len(pair) != 2 or {r["case"]["sign"] for r in pair} != {-1, 1}:
            if partial:
                continue
            raise ValueError(f"Missing winding for {name}")
        if len(free_cases([r["case"] for r in pair])) != 2:
            raise ValueError(f"Inconsistent placement {name}")
        solutions = [x for r in pair for x in r["result"].get("solutions", [])]
        diffs = [d for x in solutions for d in x.get("differences", [])]
        for label in ("all", f"R{pair[0]['case']['radius']:g}"):
            counts[label] += [1, bool(solutions), len(solutions),
                              any(d["distinct_hold"] for d in diffs),
                              any(d["distinct_approach"] for d in diffs)]
    print("group placements grasped paths varied_hold varied_approach")
    for key, values in sorted(counts.items()):
        print(key, *values)
    return counts


def replay_family(row):
    """Rebuild quantized commands and verify each path from a fresh preload."""
    import free_grasp
    import path_rollout
    import pathway_web
    from offline_pool import scene

    case, result = row["case"], row["result"]
    cfg, geom = scene(case)
    accepted = []
    for i, sol in enumerate(result.get("solutions", [])):
        path_rollout._worker.__dict__.clear()
        study = pathway_web.Search(cfg, geom, None, case["sign"], None, lambda _: None)
        study.load_refs = result["references"]
        trial = study.evaluate([np.array(sol["path_kgf"])], release_knot=sol["profile"]["release"])
        if not trial["path_ok"]:
            raise ValueError(f"{case['id']} path {i} failed replay. {trial['path_note']}")
        diff = [free_grasp.compare(cfg, prev, trial) for prev in accepted]
        if not all(d["distinct_hold"] or d["distinct_approach"] for d in diff):
            raise ValueError(f"{case['id']} path {i} lost diversity on replay")
        table, _ = pathway_web.motor_table(cfg, trial)
        trial.pop("frames")
        trial.update(differences=diff, motor_kgf=table.tolist())
        accepted.append(trial)
    return dict(case=case, geometry=geom, cfg=cfg, simulated=True,
                motor_hz=path_rollout.RATE, solutions=accepted)


def export_dataset(folder, output):
    rows = list(records(folder).values())
    if any(r["case"].get("algorithm") != "rrt_free" for r in rows):
        raise ValueError("Expected a free-grasp sweep")
    free_summary(rows)
    if not output.resolve().is_relative_to(twin.ROOT/"data/grasp-planner/analysis"):
        raise ValueError("Keep datasets under data/grasp-planner/analysis/")
    if output.exists():
        raise FileExistsError(output)
    families = [replay_family(row) for row in rows if row["result"].get("solutions")]
    with output.open("x") as stream:
        for family in families:
            print(dumps(family), file=stream)
    print(f"Replayed {sum(len(f['solutions']) for f in families)} paths into {output}")


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        c = row["case"]
        for key in ("all", f"R{c['radius']:g}", f"elevation {c['elevation']:+.1f}",
                    f"winding {c['goal'][0]:+}", f"placement {c['variant']}"):
            groups[key].append(row)
    print("group                  n  held wrap  path  goal   median_s")
    for key, group in sorted(groups.items()):
        stats = np.zeros(4, dtype=int)
        for row in group:
            r = row["result"]
            t = r.get("terminal") or {}
            held = (t.get("admissible") and t["drift_mm"] <= 2 and t["turn"] > 180
                    and t["links"] >= 3)
            stats += [bool(held), r.get("prediction", {}).get("wrapped", False),
                      r["path_ok"], r["success"]]
        median = np.median([row["seconds"] for row in group])
        print(f"{key:19} {len(group):4}", *(f"{x:4}" for x in stats), f"{median:9.1f}")


def compare(first, second):
    """Pair identical placements, objectives, model inputs and guards by ID."""
    if first.keys() != second.keys():
        raise ValueError("Different case sets")
    for key in first:
        before = first[key]["case"].copy()
        after = second[key]["case"].copy()
        if (before.pop("algorithm", "rrt_cem") != "rrt_cem"
                or after.pop("algorithm", None) != "rrt_coverage" or before != after
                or first[key]["shared"] != second[key]["shared"]):
            raise ValueError(f"Unpaired case {key}")
    for name, include in (
        ("all", lambda c: True),
        *((f"R{r}", lambda c, r=r: c["radius"] == r) for r in DEPTHS),
        ("tip up", lambda c: c["elevation"] == 90),
        ("tip down", lambda c: c["elevation"] == -90),
        ("recorded", lambda c: c["variant"] == "recorded"),
    ):
        keys = [k for k, row in first.items() if include(row["case"])]
        if not keys:
            continue
        print(name, len(keys))
        for metric in ("path_ok", "success"):
            a, b = (set(k for k in keys if rows[k]["result"][metric])
                    for rows in (first, second))
            print(f"  {metric} {len(a)} -> {len(b)}, gained {len(b-a)}, lost {len(a-b)}")
        for rows in (first, second):
            p = [rows[k]["result"].get("prediction", {}) for k in keys]
            turns = [max(0., x.get("min_turn_deg", 0)) for x in p]
            print(f"  median positive-direction arc {np.median(turns):.1f}°, "
                  f"{sum(x.get('wrapped', False) for x in p)} wraps before route/release checks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", type=Path)
    mode.add_argument("--summary", type=Path)
    mode.add_argument("--dataset", type=Path, nargs=2, metavar=("RUN", "OUTPUT_JSONL"))
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("BASELINE", "WIDER"))
    strategy = parser.add_mutually_exclusive_group()
    strategy.add_argument("--wider", action="store_true")
    strategy.add_argument("--free", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--plan", type=Path, action="append", default=[])
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if args.dataset:
        export_dataset(*args.dataset)
        return
    if args.summary:
        rows = list(records(args.summary, args.partial).values())
        if rows[0]["case"].get("algorithm") == "rrt_free":
            free_summary(rows, args.partial)
        else:
            summary(rows)
        return
    if args.compare:
        compare(*(records(folder) for folder in args.compare))
        return
    cases = controls() if args.controls else grid()
    for plan in args.plan:
        cases.extend(from_plan(plan))
    cases = check(cases, skip_blocked=True)
    if args.free:
        cases = free_cases(cases)
    if args.wider:
        for case in cases:
            case["algorithm"] = "rrt_coverage"
    # Scramble before striding over hosts so neither host gets only one winding.
    np.random.default_rng(27).shuffle(cases)
    output = args.generate.resolve()
    if not output.is_relative_to(twin.ROOT/"data/grasp-planner/analysis"):
        parser.error("Keep generated cases under data/grasp-planner/analysis/")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        print(dumps(cases), file=stream)
    print(f"{len(cases)} cases in {output}")


if __name__ == "__main__":
    main()
