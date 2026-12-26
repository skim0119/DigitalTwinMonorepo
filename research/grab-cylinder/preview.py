"""Independent nominal-start VFP attempts. Never construct an executable rig job."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np

import cylinder_r20
from batch import outcome
from goals import Goal, WARM, HZ, FPS, forces, inputs, ramp, trace
from plant import Arm, LENGTHS, PROFILE, RADII, TRANSMISSION
from policy import MOTOR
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


def routes(yaw, speed, rng, tip_yaw=None):
    """Return the complete motor timeline including the route-specific exit."""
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


def contact_side(sim, start, end, center, normal):
    """Side of the most proximal loaded link relative to the base vertical."""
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


def friction_check(trial, model, cfg, geom):
    """Replay the same commands, keeping a failed sensitivity check visible."""
    steps = ramp(np.array(trial["knots_60hz"]) / FPS, trial["bend_knots_N_deg"])
    target, arm = model
    p = trial["prediction"]
    try:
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


def discover(cfg, geom, requested, workers):
    target = scene(cfg, geom)
    fit = cfg.get("simulation_fit", "vfp")
    arm = preload(target, fit)
    center = np.asarray(geom["center_mm"])
    axis = np.asarray(geom["axis"])
    normal = cylinder_r20.approach_normal(geom, cfg["length_mm"])
    yaw = np.degrees(np.arctan2(normal[1], normal[0]))
    tip_yaw = None
    if cfg["cylinder"] == cylinder_r20.NAME or "r20_side_z_mm" in cfg:
        tip = center + (cfg["length_mm"] / 2 + cfg["r20_tip_offset_mm"]) * axis
        tip_yaw = np.degrees(np.arctan2(tip[1], tip[0]))
    rng = np.random.default_rng(18)

    def simulate(route):
        knots, vectors, k = route
        release = int(knots[k])
        trial = dict(start=0, hold=release - FPS, release=release, stop=int(knots[-1]))
        try:
            steps = ramp(knots / FPS, vectors)
            sim = trace(arm.fork(), forces(steps, WARM))
            via = None
            if tip_yaw is not None:
                via = cylinder_r20.check_path(sim["poses"], geom, cfg, RADII)
            turns = sim["turn_deg"][trial["hold"] * 4 : trial["release"] * 4]
            sign = 1 if turns.min() > 0 else -1 if turns.max() < 0 else 0
            if not sign:
                return
            goal = requested or [sign, 0, 90]
            report = outcome(target, sim, trial, Goal(*goal))
            if not (report["admissible"] and report["rest"]["ready"]):
                return
            # Score actual winding even when a requested winding was missed.
            report["winding"] = sign
            if via is not None:
                report["via_tip"] = bool(via[: trial["hold"] * 4].any())
            report["side"] = contact_side(
                sim, trial["hold"] * 4, release * 4, center, normal
            )
            report["turn"] = float((sign * turns).min())
            score = report["turn"] + 5 * min(report["min_links"], 3)
            if requested:
                score -= 2 * abs(report["axial_mm"] - goal[1])
                score -= 3 * abs(report["angle_deg"] - goal[2])
            else:
                report["matched"] = report["success"] = None
            shape = sim["poses"][trial["hold"] * 4 : trial["release"] * 4, :, :3].mean(
                0
            )
            return (
                score,
                shape,
                dict(
                    **trial,
                    fit=fit,
                    goal=requested,
                    prediction=report,
                    vectors=vectors[1:k].tolist(),
                    knots_60hz=knots.tolist(),
                    bend_knots_N_deg=vectors.tolist(),
                    frames=frames(sim["poses"], trial),
                ),
            )
        except (ValueError, RuntimeError, FloatingPointError):
            return

    with ThreadPoolExecutor(workers) as pool:
        choices = [
            r
            for r in pool.map(simulate, routes(yaw, cfg["speed"], rng, tip_yaw))
            if r is not None
        ]
    if not choices:
        raise ValueError(
            "No sustained contact with a clear release. Try another placement or speed."
        )

    def key(candidate):
        p = candidate[2]["prediction"]
        return p["winding"], p["side"]

    selected = []
    for _ in range(min(8, len(choices))):

        def rank(row):
            distance = min(
                (
                    1000
                    * np.sqrt(
                        np.average(((row[1] - s[1]) ** 2).sum(1), weights=LENGTHS)
                    )
                    for s in selected
                ),
                default=0,
            )

            sign, side = key(row)
            # Alternate measured windings. If one side is unavailable,
            # fill the remaining slots from the other family.
            priority = (
                (sign == requested[0])
                if requested
                else -sum(key(s)[0] == sign for s in selected)
            )
            diverse = 0 if requested else -sum(key(s)[1] == side for s in selected)
            return (
                priority,
                diverse,
                row[0] + min(distance, 40) * (0.4 if requested else 1.5),
            )

        selected.append(
            choices.pop(max(range(len(choices)), key=lambda i: rank(choices[i])))
        )
    trials = [row[2] for row in selected]
    with ThreadPoolExecutor(workers) as pool:
        for percent in (-1, 1):
            variant = replace(target, friction=target.friction * (1 + percent / 100))
            model = variant, preload(variant, fit)
            checks = [pool.submit(friction_check, t, model, cfg, geom) for t in trials]
            for trial, check in zip(trials, checks, strict=True):
                trial["prediction"].setdefault("friction_check", {})[
                    f"{percent:+}%"
                ] = check.result()
    return trials
