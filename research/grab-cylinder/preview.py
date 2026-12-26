"""Independent nominal-start VFP attempts. Never construct an executable rig job."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np

import cylinder_r20
import rig
from batch import outcome
from goals import BASE, Goal, WARM, HZ, FPS, forces, inputs, predict_map, ramp, tendon_ramp, trace
from plant import Arm, LENGTHS, PROFILE, RADII, TRANSMISSION
from policy import MAX_TENDON_FORCE_N, MOTOR
from rig_plan import scene

# Approach knots from the R20 sweep. Re-simulate at every placement.
SEEDS = np.array(
    [
        [[4.28, -96.14], [38.49, -67.45], [43.93, -37.62]],
        [[9.88, -90.39], [49, -46.42], [45.97, -60.82]],
        [[2.73, -84.77], [47.43, -50.28], [47.55, -69.18]],
    ]
)

# Five approach knots, in N and degrees relative to the horizontal approach.
# Lift clear, sweep over the cylinder, let the tip descend, then pull back.
OVER = np.array(
    [
        [[48, -113.3], [41, -59.1], [44, 45.6], [0.7, -49.1], [44.7, 170.1]],
        [[45, -119.9], [49, -73], [36.7, 44.3], [0, -40.3], [49, 169.8]],
        [[41.2, -115.5], [49, -46.8], [36.8, 47.3], [0.7, -37.1], [49, 174.9]],
        [[48, -116.5], [41, -69], [35.8, 39.6], [0, -35.7], [41.6, 167.6]],
        [[48.8, -120.8], [40.6, -53.4], [41, 35.2], [0, -61], [40.8, 167.3]],
        [[46.6, -119.1], [44.7, -63.3], [36.3, 47.7], [0, -32.5], [47.1, 178.7]],
    ]
)


# Sweeps beyond the single marker, then down toward the barrel. The first
# two headings follow the tip bearing, the rest follow the approach normal.
TIP = np.array(
    [
        [[29.08, -26.86], [32.82, 32.60], [40.67, 8.48], [49, 17.52], [48.4, -12.62]],
        [[26.84, 18.33], [29.78, -25.9], [34.29, 0.2], [45.52, 19.85], [46.44, -12.88]],
        [
            [30.86, 14.47],
            [39.69, -44.68],
            [40.67, 12.5],
            [48.27, 21.12],
            [47.27, -14.7],
        ],
    ]
)


def upright(axis):
    return axis[2] >= np.cos(np.deg2rad(15))


def lateral_axis(axis, center):
    """Left looking from the hanging arm toward the cylinder, tip up."""
    left = np.cross(axis, [center[0], center[1], 0])
    if np.linalg.norm(left) < 1e-6:
        raise ValueError("Cylinder centered on the hanging arm. Move it sideways.")
    return left / np.linalg.norm(left)


def side_sweeps(yaw, speed):
    """Lift away from the mount, sweep in laterally and retrace before unloading."""
    for side in (-1, 1):
        for lift, sweep in ((110, 50), (150, 50), (150, 70), (180, 90)):
            for entry in (-5, -15, -25, -35):
                for force, curl in ((33, None), (40, None), (49, None),
                                    (45, -35), (45, -55), (45, -75)):
                    row = [[47, lift], [46, sweep], [force, entry]]
                    if curl is not None:
                        row.append([48, curl])
                    bends = [[f, yaw + side * a] for f, a in row]
                    n = len(bends)
                    times = [54] + [42] * (n - 1)
                    exit_times = [42] * (n - 1) + [60]
                    ticks = [0, *(round(t / speed) for t in times), 75,
                             *(round(t / speed) for t in exit_times), 144]
                    zero = [0, 0]
                    yield np.cumsum(ticks), np.array([zero, *bends, *reversed(bends),
                                                      zero, zero]), n + 1


def lift_routes(yaw, handedness, speed, rng):
    """Curl high, cross the barrel, close, then lift back out before relaxing.

    Each pair describes a resultant pull in N and a bearing relative to the
    barrel normal, positive toward the free end. The scale is distributed
    over the three facing guides, never commanded on a single tendon.
    """
    lift = np.array([[60.53, -147.16], [58.52, -97.19], [65.44, -25.39], [80.84, 3.28]])
    peel = np.array([[76, -20], [53, -91], [50, -148], [60, -240]])
    # Keep the high bend through the return sweep. Unloading at the far
    # contact can drag the distal links across the mount or leave them hooked.
    ticks = np.cumsum([0, *[round(34 / speed)] * 5, 75,
                       *[round(36 / speed)] * 4, round(46 / speed), 144])
    guides = np.arange(6) * 60
    for i in range(32):
        row = np.vstack([lift, [76, 130.5], peel])
        if i < 8:
            row[4] = [76 - 3 * (i % 4), 130.5 + 1.5 * (i // 4)]
        else:
            # Change the crossover independently of the grip and peel.
            scale = (0.35, 1, 2.5)[i % 3]
            row += scale * rng.normal(size=row.shape) * [
                [5, 6], [6, 6], [7, 5], [6, 3], [6, 4],
                [6, 6], [4, 6], [3, 6], [5, 10],
            ]
        magnitude, bearing = row.T
        angle = yaw + handedness * bearing
        # Sum of squared projections on the facing guides is 3/2.
        weight = np.maximum(0, np.cos(np.radians(angle[:, None] - guides)))
        pulls = (weight * (magnitude[:, None] / 1.5)).clip(
            0, min(48.9, MAX_TENDON_FORCE_N - BASE)
        )
        zero = np.zeros(6)
        yield ticks, np.vstack([zero, pulls[:5], pulls[4:], zero, zero]), 6


def routes(yaw, speed, rng, tip_yaw=None, *, vertical=False, winding=None):
    """Return the complete motor timeline including the route-specific exit."""
    if vertical:
        yield from side_sweeps(yaw, speed)
    families = [
        (SEEDS, [54, 39, 36], [[6, 38], [12, 25], [4, 9]], yaw + 62),
        (OVER, [42] * 5, [[2, 6], [4, 5], [4, 5], [1, 8], [3, 5]], yaw),
    ]
    if tip_yaw is not None:
        offsets = np.array([tip_yaw, tip_yaw, yaw, yaw, yaw])
        families.append(
            (TIP, [42] * 5, [[5, 14], [5, 12], [4, 8], [4, 7], [3, 6]], offsets)
        )
    for seeds, duration, jitter, offset in families:
        rows = np.tile(seeds, (48 // len(seeds), 1, 1))
        rows[len(seeds) :] += rng.normal(size=rows[len(seeds) :].shape) * jitter
        rows[:, :, 0] = rows[:, :, 0].clip(0, 49)
        rows[:, :, 1] += offset
        for i, row in enumerate(rows):
            if seeds is OVER:
                # Peel off before crossing back. A direct unload can stay hooked.
                recovery = [[48, yaw - 20], [48, yaw - 140]]
                if i % 3 != 1:
                    recovery.append([18, yaw + 76] if i % 3 == 0 else [40, yaw + 104])
                exit_times = [42] * len(recovery) + [54]
            else:
                recovery, exit_times = [], [60]
            knots = np.cumsum(
                [
                    0,
                    *[round(t / speed) for t in duration],
                    75,
                    *[round(t / speed) for t in exit_times],
                    90 if recovery else 144,
                ]
            )
            vectors = [[0, 0], *row, row[-1], *recovery, [0, 0], [0, 0]]
            yield knots, np.array(vectors), len(row) + 1

    if tip_yaw is not None and not vertical:
        handedness = np.sign(np.sin(np.deg2rad(tip_yaw - yaw)))
        if handedness and winding in (None, handedness):
            yield from lift_routes(yaw, handedness, speed, rng)


def replay_steps(trial):
    times = np.array(trial["knots_60hz"]) / FPS
    if "tendon_knots_n" in trial:
        return tendon_ramp(times, np.asarray(trial["tendon_knots_n"]) - BASE)
    return ramp(times, trial["bend_knots_N_deg"])


def contact_side(sim, start, end, center, normal, axis=None):
    """Lateral entry for upright targets, otherwise proximal hold contact."""
    if axis is not None and upright(axis):
        hit = sim["active"][:end]
        when = np.flatnonzero(hit.any(axis=1))
        if not len(when):
            return None
        i = when[0]
        first = sim["contact"][i, hit[i], :3].mean(axis=0) * 1000
        return "Left" if (first - center) @ lateral_axis(axis, center) > 0 else "Right"
    active = sim["active"][start:end]
    valid = active.any(axis=1)
    if not valid.any() or np.linalg.norm(normal) < 1e-6:
        return None
    contact = sim["contact"][start:end, :, :3]
    points = contact[np.arange(len(active)), active.argmax(axis=1)][valid] * 1000
    offset = (points - center) @ (normal / np.linalg.norm(normal))
    if offset.min() > 0:
        return "Far"
    if offset.max() < 0:
        return "Near"
    return "Mixed"


def tip_ball(poses, cfg):
    last = poses[:, -1, :3]
    tangent = (last - poses[:, -2, :3]) / LENGTHS[-1]
    return last * 1000 + cfg.get("tip_extension_mm", rig.TIP_EXTENSION_MM) * tangent


def marker_cost(report, poses, cfg, geom):
    if "r20_balls_mm" not in geom:
        return 0.0
    closest = float(rig.point_spacing(tip_ball(poses, cfg), geom["r20_balls_mm"]).min())
    report["marker_spacing_mm"] = closest
    return rig.spacing_penalty(closest)


def frames(poses, trial):
    """Downsample link endpoints to 20 Hz."""
    start, end = trial["start"] * 4, trial["stop"] * 4
    return (poses[start + 3 : end : 12, :, :3] * 1000).round(2).tolist()


def fits():
    """The two calibration studies require private files on this workstation."""
    options = {"vfp": "Deployed VFP"}
    if TRANSMISSION.is_file():
        options["transmission"] = "Transmission"
        if PROFILE.is_file():
            options["profile"] = "L2 profile"
    return options


def preload(target, fit="vfp"):
    arm = Arm(target, fit=fit)
    arm.advance(inputs(WARM, MOTOR, HZ))
    return arm


def friction_check(trial, model, cfg, geom, sim=None):
    """Replay the same commands, keeping a failed sensitivity check visible."""
    steps = replay_steps(trial)
    target, arm = model
    p = trial["prediction"]
    try:
        if sim is None:
            sim = trace(arm.fork(), forces(steps, WARM))
        metrics = outcome(target, sim, trial, Goal(p["winding"], 0, 90))
    except (ValueError, RuntimeError, FloatingPointError):
        return ["simulation failed"]
    issues = []
    if cfg["cylinder"] == cylinder_r20.NAME or "r20_side_z_mm" in cfg:
        try:
            cylinder_r20.check_path(sim["poses"], geom, cfg, RADII)
        except ValueError:
            issues.append("marker clearance lost")
    if not metrics["admissible"]:
        issues.append("model limits exceeded")
    if not metrics["rest"]["ready"]:
        issues.append("release incomplete")
    if metrics["min_turn_deg"] <= 0 or (p["wrapped"] and not metrics["wrapped"]):
        issues.append("wrap lost")
    return issues


def search_failure(rejections):
    counts = Counter(rejections)
    details = ", ".join(f"{n} {reason}" for reason, n in counts.most_common())
    return f"No plan retained from {sum(counts.values())} paths. {details}."


def route_batch(cfg, geom, requested):
    """Generate the same ordered routes on the coordinator and every worker."""
    center = np.asarray(geom["center_mm"])
    axis = np.asarray(geom["axis"])
    normal = cylinder_r20.approach_normal(geom, cfg["length_mm"])
    yaw = np.degrees(np.arctan2(normal[1], normal[0]))
    tip_yaw = None
    if cfg["cylinder"] == cylinder_r20.NAME or "r20_side_z_mm" in cfg:
        tip = center + (cfg["length_mm"] / 2 + cfg["r20_tip_offset_mm"]) * axis
        tip_yaw = np.degrees(np.arctan2(tip[1], tip[0]))
    return list(routes(yaw, cfg["speed"], np.random.default_rng(18), tip_yaw,
                       vertical=upright(axis), winding=requested[0] if requested else None))


def discover(cfg, geom, requested, workers, *, shard=None, rejected=None,
             screen_only=False, progress=lambda message: None):
    progress("Preparing cylinder and arm preload…")
    target = scene(cfg, geom)
    fit = cfg.get("simulation_fit", "vfp")
    arm = preload(target, fit)
    center = np.asarray(geom["center_mm"])
    axis = np.asarray(geom["axis"])
    normal = cylinder_r20.approach_normal(geom, cfg["length_mm"])
    marked = cfg["cylinder"] == cylinder_r20.NAME or "r20_side_z_mm" in cfg

    def commands(route):
        interpolate = tendon_ramp if route[1].shape[1] == 6 else ramp
        return forces(interpolate(route[0] / FPS, route[1]), WARM)

    def simulate(route, sim=None):
        knots, vectors, k = route
        release = int(knots[k])
        trial = dict(start=0, hold=release - FPS, release=release, stop=int(knots[-1]))
        try:
            if sim is None:
                sim = trace(arm.fork(), commands(route))
            via = None
            if marked:
                try:
                    via = cylinder_r20.check_path(sim["poses"], geom, cfg, RADII)
                except ValueError as exc:
                    return "blocked by mount" if "mount" in str(exc) else "blocked by tip marker"
            turns = sim["turn_deg"][trial["hold"] * 4 : trial["release"] * 4]
            sign = 1 if turns.min() > 0 else -1 if turns.max() < 0 else 0
            if not sign:
                return "without sustained winding" if sim["active"].any() else "missed"
            goal = requested or [sign, 0, 90]
            report = outcome(target, sim, trial, Goal(*goal))
            if not report["admissible"]:
                return "outside model limits"
            if not report["rest"]["ready"]:
                return "without clear release"
            # Score actual winding even when a requested winding was missed.
            report["winding"] = sign
            if via is not None:
                report["via_tip"] = bool(via[: trial["hold"] * 4].any())
            report["side"] = contact_side(
                sim, trial["hold"] * 4, release * 4, center, normal, axis
            )
            report["turn"] = float((sign * turns).min())
            report["wrapped"] = report["turn"] > 180 and report["min_links"] >= 3
            score = report["turn"] + 5 * min(report["min_links"], 3)
            score -= marker_cost(report, sim["poses"], cfg, geom)
            if requested:
                score -= 2 * abs(report["axial_mm"] - goal[1])
                score -= 3 * abs(report["angle_deg"] - goal[2])
            else:
                report["matched"] = report["success"] = None
            shape = sim["poses"][trial["hold"] * 4 : trial["release"] * 4, :, :3].mean(
                0
            )
            if vectors.shape[1] == 6:
                trial.update(family="High sweep", tendon_knots_n=(vectors + BASE).tolist())
            else:
                trial.update(vectors=vectors[1:k].tolist(), bend_knots_N_deg=vectors.tolist())
            return (
                score,
                shape,
                dict(
                    **trial,
                    fit=fit,
                    goal=requested,
                    prediction=report,
                    knots_60hz=knots.tolist(),
                    frames=frames(sim["poses"], trial),
                ),
            )
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            detail = str(exc).partition("\n")[0][:120] or type(exc).__name__
            return f"simulation errors ({detail})"

    batch = route_batch(cfg, geom, requested)
    if shard:
        batch = batch[shard[0] :: shard[1]]
    choices = []
    reasons = Counter()
    progress(f"Simulating routes · 0 of {len(batch)}")
    with ThreadPoolExecutor(workers) as pool:
        results = predict_map(pool, arm, batch, commands, simulate)
        for done, result in enumerate(results, 1):
            if isinstance(result, str):
                reasons[result] += 1
            else:
                if screen_only:
                    result[2]["_route"] = shard[0] + (done - 1) * shard[1]
                choices.append(result)
            progress(f"Simulating routes · {done} of {len(batch)}")
    if rejected is not None:
        rejected.update(reasons)
    if shard:
        # Keep the exact hold shape for a second diversity pass across workers.
        for score, shape, trial in choices:
            trial["_rank"] = [score, shape.tolist()]
        if screen_only:
            # Local pruning can discard a globally distinct alternative.
            return [trial for _, _, trial in choices]
        if not choices:
            return []
    if not choices:
        raise ValueError(search_failure(reasons))

    progress(f"Comparing {len(choices)} candidate holds…")
    trials = select(choices, requested)
    reports = friction_reports(cfg, geom, trials, workers, (-1, 1), progress)
    for trial, report in zip(trials, reports, strict=True):
        trial["prediction"]["friction_check"] = report
    return trials


def friction_reports(cfg, geom, trials, workers, percents, progress):
    """Validate only the globally selected holds, using the same commands."""
    target = scene(cfg, geom)
    fit = cfg.get("simulation_fit", "vfp")
    reports = [{} for _ in trials]
    total = len(percents) * len(trials)
    done = 0
    progress(f"Checking friction ±1% · 0 of {total}")
    with ThreadPoolExecutor(workers) as pool:
        for percent in percents:
            variant = replace(target, friction=target.friction * (1 + percent / 100))
            model = variant, preload(variant, fit)
            def check(t, sim=None):
                return friction_check(t, model, cfg, geom, sim)

            def replay(t):
                return forces(replay_steps(t), WARM)

            checks = predict_map(pool, model[1], trials, replay, check)
            for report, issues in zip(reports, checks, strict=True):
                report[f"{percent:+}%"] = issues
                done += 1
                progress(f"Checking friction ±1% · {done} of {total}")
    return reports


def select(choices, requested):
    """Keep perceptibly different hold shapes within each approach family."""
    def key(candidate):
        p = candidate[2]["prediction"]
        return p["winding"], p["side"], p.get("via_tip", False)

    selected = []
    nearest = {id(row): np.inf for row in choices}
    while choices:

        def rank(row):
            distance = nearest[id(row)]
            sign, side, _ = key(row)
            priority = (
                (sign == requested[0])
                if requested
                else -sum(key(s)[0] == sign for s in selected)
            )
            diverse = 0 if requested else -sum(key(s)[1] == side for s in selected)
            return (
                priority,
                diverse,
                row[2]["prediction"].get("wrapped", False),
                row[0] + min(distance, 40) * (0.4 if requested else 1.5),
            )

        best = max(choices, key=rank)
        selected.append(best)
        remaining = []
        for row in choices:
            distance = 1000 * np.sqrt(
                np.average(((row[1] - best[1]) ** 2).sum(1), weights=LENGTHS)
            )
            nearest[id(row)] = min(nearest[id(row)], distance)
            if key(row) != key(best) or distance >= 4.0:
                remaining.append(row)
        choices = remaining
    trials = [row[2] for row in selected]
    if requested and any(t["prediction"]["winding"] == requested[0] for t in trials):
        # If both directions exist, clicking an opposite alternative chooses
        # that winding. Only a genuinely missed direction needs a new search.
        for trial in trials:
            p = trial["prediction"]
            if p["winding"] != requested[0]:
                trial["goal"] = None
                p.update(matched=None, success=None, min_turn_deg=p["turn"])
    return trials
