"""Cross-entropy search on the release suffix of a fixed motor profile."""
from time import perf_counter

import numpy as np

import cylinder_r20
import goals
import rig
from path_rollout import REST, SUB, command_table, controls, pack, restore
from plant import Arm, RADII
from policy import observe
from rig_plan import motor_forces, scene, warm_start


def suffix(loads, initial, speed):
    tail = np.vstack((np.column_stack((loads, np.zeros(len(loads)))),
                      [*REST, 0], [*REST, 3]))
    if speed != 1:
        _, ends = controls(tail, initial)
        tail[:, 6] = np.ceil(np.diff([0, *ends])/SUB/speed)/rig.RATE
    return tail


def seeds(prefix, geom, count, rng):
    angle = np.degrees(np.arctan2(geom["axis"][1], geom["axis"][0]))
    # Sample both senses of rotation about the free end, then counterbend.
    offsets = np.array([[75, 30, -10, -145], [95, 40, 0, 175],
                        [45, 0, -45, -110], [0, -40, -100, -160],
                        [-30, 0, 45, 135], [-65, 20, 90, 175]])
    ids = np.arange(count) % len(offsets)
    headings = angle + offsets[ids] + rng.normal(0, 17, (count, 4))
    strength = rng.uniform([1.4, 1.6, 1., .3], [3.2, 3.3, 3., 2.8], (count, 4))
    w = np.maximum(0, np.cos(np.radians(headings[..., None]-60*np.arange(6))))
    pop = w * (strength[..., None] / w.max(axis=2, keepdims=True))
    # Some candidates start along the approach in reverse.
    for i in range(0, count, 4):
        pop[i, :3] = prefix[np.linspace(len(prefix)-2, 0, 4, dtype=int)[1:], :6]
    return pop


def assess(arm, poses, normal, start, cfg, geom):
    sim = observe(arm.target, poses, normal, arm.surface(poses))
    xyz = poses[:, :, :3]*1000
    delta = xyz[-1] - start
    rms = float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))
    tip = float(np.linalg.norm(delta[-1]))
    gap = float(sim["gap_mm"][-rig.RATE//2:].min())
    drift = float(np.linalg.norm(xyz[-rig.RATE//4:]-xyz[-1], axis=2).max())
    overlap = max(0., -float(sim["gap_mm"].min())-.59)
    sep = max(0., -float(sim["separation_mm"].min()))
    route = True
    if "r20_side_z_mm" in cfg:
        try:
            cylinder_r20.check_path(poses, geom, cfg, RADII)
        except ValueError:
            route = False
    released = gap > 5 and not normal[-rig.RATE//2:].any() and drift <= 4
    # Reward progress along the cylinder while still caught. A contact gap
    # alone gives almost no gradient when every candidate remains wrapped.
    relative = xyz[:, -1]-geom["center_mm"]
    along = relative @ geom["axis"]
    progress = max(0., cfg["length_mm"]/2+25-float(along.max()))
    cost = rms + .25*tip + 15*max(0., drift-4) + 60*overlap + 30*sep
    if not released:
        cost += 180 + progress + 4*max(0., 5-gap)
    if not route:
        cost += 450
    return dict(cost=float(cost), rms=rms, tip=tip, gap=gap, route=route,
                valid=bool(route and released and not overlap and not sep))


def score_group(rows, arm, start, cfg, geom):
    runs = arm.predict_many(rows, stride=SUB)
    return [assess(arm, p, n, start, cfg, geom) for p, n in runs]


def freeze(cfg, geom, prefix):
    arm = Arm(scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
    start = warm_start(arm, cfg.get("rest_bends"))["poses"][-1, :, :3]*1000
    table, _ = command_table(prefix)
    frozen = motor_forces(table)
    arm.advance(frozen)
    return dict(state=pack(**{f"field{i}": x for i, x in enumerate(arm.state)}),
                start=start.tolist(), ticks=len(frozen))


def score_rows(cfg, geom, origin, rows):
    arm = Arm(scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
    restore(arm, origin["state"])
    # Expand before slicing so the delayed commands at the seam are exact.
    forces = [motor_forces(command_table(path)[0])[origin["ticks"]:] for path in rows]
    groups = goals.schedule_rows(score_group, forces, arm, np.asarray(origin["start"]), cfg, geom)
    return dict(reports=[r for _, _, group in groups for r in group])


def optimize(cfg, geom, prefix, progress, count=32, rounds=6, seed=41, dispatch=None):
    begin = perf_counter()
    prefix = np.asarray(prefix, float)
    if dispatch is None:
        origin = freeze(cfg, geom, prefix)

        def dispatch(paths):
            return score_rows(cfg, geom, origin, paths)["reports"]

    rng = np.random.default_rng(seed)
    pop = seeds(prefix, geom, count, rng)
    archive = []
    for generation in range(rounds):
        pop = np.clip(pop, 0, min(cfg.get("target_limit_kgf", rig.POINT_TARGET), rig.POINT_TARGET))
        paths = [np.vstack((prefix, suffix(row, prefix[-1, :6], cfg["speed"]))) for row in pop]
        scores = dispatch(paths)
        archive.extend(zip(scores, pop, paths, strict=True))
        archive.sort(key=lambda item: (not item[0]["valid"], item[0]["cost"]))
        best = archive[0][0]
        progress(f"Release CEM {generation+1}/{rounds} · {best['rms']:.1f} mm RMS · "
                 f"{best['gap']:.1f} mm gap · {sum(s['valid'] for s in scores)} clear")
        elite = np.array([row for _, row, _ in archive[:max(4, count//5)]])
        sigma = np.maximum(elite.std(axis=0), .22*.75**generation)
        pop = rng.normal(elite.mean(axis=0), sigma, (count, *elite.shape[1:]))
        # Preserve correlated solutions and vary just one part of an unwind.
        for i in range(count//2):
            row = elite[i % len(elite)].copy()
            j = rng.integers(len(row))
            row[j] += rng.normal(0, rng.choice([.08,.25,.6]), 6)
            pop[i] = row
    return dict(paths=[path.tolist() for _, _, path in archive[:3]],
                scores=[r for r, _, _ in archive[:3]], seconds=perf_counter()-begin,
                candidates=count*rounds)
