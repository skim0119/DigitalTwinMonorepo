"""Independent nominal-start VFP attempts. Never construct an executable rig job."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np

import cylinder_r20
from batch import outcome
from goals import Goal, WARM, HZ, FPS, forces, inputs, ramp, trace
from plant import Arm, LENGTHS, RADII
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


def frames(poses, trial):
    """Downsample link endpoints to 20 Hz, preserving the last frame."""
    start, end = trial["start"] * 4, trial["stop"] * 4
    return (poses[start + 3 : end : 12, :, :3] * 1000).round(2).tolist()


def discover(cfg, geom, requested, workers):
    target = scene(cfg, geom)
    arm = Arm(target)
    arm.advance(inputs(WARM, MOTOR, HZ))
    center = np.asarray(geom["center_mm"])
    axis = np.asarray(geom["axis"])
    foot = center - axis * (center[:2] @ axis[:2]) / max(axis[:2] @ axis[:2], 1e-9)
    yaw = np.degrees(np.arctan2(foot[1], foot[0]))
    rng = np.random.default_rng(18)
    rows = np.tile(SEEDS, (16, 1, 1))
    rows[:, :, 1] += yaw + 62
    rows[3:] += rng.normal(size=rows[3:].shape) * [[6, 38], [12, 25], [4, 9]]
    rows[:, :, 0] = rows[:, :, 0].clip(0, 49)
    rows[3:9, -1, 1] += 180
    speed = cfg["speed"]
    knots = np.cumsum(
        [
            0,
            *[round(dt * FPS / speed) for dt in (0.9, 0.65, 0.6)],
            75,
            round(FPS / speed),
            144,
        ]
    )
    trial = dict(
        start=0, hold=int(knots[4] - FPS), release=int(knots[4]), stop=int(knots[-1])
    )

    def simulate(row):
        try:
            steps = ramp(knots / FPS, [[0, 0], *row, row[-1], [0, 0], [0, 0]])
            sim = trace(arm.fork(), forces(steps, WARM))
            if cfg["cylinder"] == cylinder_r20.NAME:
                cylinder_r20.check_path(sim["poses"], geom, cfg, RADII)
            turns = sim["turn_deg"][trial["hold"] * 4 : trial["release"] * 4]
            sign = 1 if np.mean(turns) >= 0 else -1
            goal = requested or [sign, 0, 90]
            report = outcome(target, sim, trial, Goal(*goal))
            if not (report["admissible"] and report["rest"]["ready"]):
                return
            # Score actual winding even when a requested winding was missed.
            report["winding"] = sign
            report["turn"] = float((sign * turns).min())
            score = report["turn"] + 5 * min(report["min_links"], 3)
            if requested:
                score -= 150 * (sign != goal[0])
                if report["angle_deg"] is not None:
                    score -= 2 * abs(report["axial_mm"] - goal[1])
                    score -= 3 * abs(report["angle_deg"] - goal[2])
                else:
                    score -= 400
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
                    goal=requested,
                    prediction=report,
                    vectors=row.tolist(),
                    frames=frames(sim["poses"], trial),
                ),
            )
        except (ValueError, RuntimeError, FloatingPointError):
            return

    with ThreadPoolExecutor(workers) as pool:
        choices = [r for r in pool.map(simulate, rows) if r is not None]
    if not choices:
        raise ValueError("No clear release found. Move the cylinder and refresh.")
    selected = []
    for _ in range(min(3, len(choices))):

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
            return row[0] + min(distance, 40) * (0.4 if requested else 1.5)

        selected.append(
            choices.pop(max(range(len(choices)), key=lambda i: rank(choices[i])))
        )
    return [row[2] for row in selected]
