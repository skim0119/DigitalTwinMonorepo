"""Automatic goal repetitions on independent planning and execution twins only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from time import perf_counter
from uuid import uuid4

import numpy as np

from goals import (
    BASE,
    DEFAULTS,
    DELAY,
    HZ,
    PRELOAD_KGF,
    Goal,
    limits,
    measure,
    plan,
    rest_metrics,
    trace,
    window,
)
from opposite import case
from plant import Arm, LENGTHS
from policy import (
    FPS,
    MAPPING,
    MAX_TENDON_FORCE_N,
    MOTOR,
    NEWTONS_PER_KGF,
    PINS,
    checked_rates,
    inputs,
)
from target import ROOT, scene_data
from task import INDICES

SCALE = MOTOR["force_kgf_per_step"] * NEWTONS_PER_KGF
K = HZ // FPS


def track(steps, rng, noise=1.0, feedback=True):
    """Virtual tension tracking at 60 Hz. Only past simulated tension readings enter feedback."""
    steps = np.asarray(steps, dtype=float)
    checked_rates(steps)
    base = round(BASE / SCALE)
    gain = noise * rng.uniform(-0.02, 0.02, 6)
    phase = rng.uniform(0, 2 * np.pi, 6)
    actual = np.zeros_like(steps, dtype=float)
    sensed = np.zeros_like(actual)
    issued = np.zeros_like(actual)
    estimate = np.ones(6)
    rate = PINS["max_step_rate"] // FPS
    ceiling = min(PINS["max_tightening_steps"], int(MAX_TENDON_FORCE_N / SCALE))
    for i, desired in enumerate(steps):
        # Update the per-guide gain estimate from the previous sample aligned
        # with its actual command. Excitation below 2 N is too small to use.
        j = i - 1 - DELAY
        if feedback and j >= 0:
            demand = issued[j, MAPPING] * SCALE - BASE
            use = demand > 2
            ratio = (sensed[i - 1, use] - BASE) / demand[use]
            estimate[use] += 0.18 * (ratio.clip(0.95, 1.05) - estimate[use])
        command = desired.copy()
        command[list(MAPPING)] += np.rint(
            np.maximum(desired[list(MAPPING)] - base, 0) * (1 / estimate - 1)
        )
        last = issued[i - 1] if i else np.zeros(6)
        issued[i] = command.clip(last - rate, last + rate).clip(0, ceiling)
        # Gain error plus a slower drift on the effort above preload.
        if i >= DELAY:
            force = (
                issued[i - DELAY, MAPPING]
                * MOTOR["force_kgf_per_step"]
                * NEWTONS_PER_KGF
            )
            bias = gain + noise * 0.004 * np.sin(2 * np.pi * i / (FPS * 3) + phase)
            actual[i] = np.minimum(
                force + np.maximum(force - BASE, 0) * bias, MAX_TENDON_FORCE_N
            )
        sensed[i] = actual[i] + rng.normal(0, noise * 0.01, 6)
    checked_rates(issued)
    prior = np.vstack((np.zeros((1, 6)), actual[:-1]))
    fraction = np.arange(1, K + 1)[None, :, None] / K
    applied = (prior[:, None, :] + (actual - prior)[:, None, :] * fraction).reshape(
        -1, 6
    )
    return dict(
        issued_steps=issued,
        measured_n=sensed,
        applied_n=applied,
        gain_error=gain,
        drift_phase=phase,
    )


def outcome(target, sim, trial, goal):
    a, b, c = (trial[k] * K for k in ("start", "release", "stop"))
    hold = measure(target, window(sim, a, b), goal, HZ)
    rest = rest_metrics(window(sim, b, c), HZ)
    bounds = limits(window(sim, a, c))
    clear = float(sim["gap_mm"][a : a + round(0.9 * HZ)].min())
    return dict(
        **hold,
        rest=rest,
        **bounds,
        approach_gap_mm=clear,
        success=bool(
            hold["matched"] and rest["ready"] and bounds["admissible"] and clear > 3
        ),
    )


def compare(sim, trials):
    """Length-weighted RMS difference between hold-averaged link endpoints, mm."""
    shapes = np.array(
        [sim["poses"][r["hold"] * K : r["release"] * K, :, :3].mean(0) for r in trials]
    )
    delta = shapes[:, None] - shapes[None, :]
    return 1000 * np.sqrt(np.average((delta**2).sum(-1), axis=-1, weights=LENGTHS))


def execute(target, steps, goals, trials, seed, noise=1):
    rng = np.random.default_rng(seed)
    control = track(steps, rng, noise)
    actual = replace(target, friction=target.friction * (1 + noise * 0.0075))
    # No planner snapshots, contact labels or synthetic mocap are available
    # to the force servo. This is one continuous forward solve.
    sim = trace(Arm(actual), control["applied_n"])
    markers = sim["poses"][:, INDICES, :3] * 1000
    control["markers_mm"] = markers + rng.normal(0, 0.15 * noise, markers.shape)
    scores = [outcome(actual, sim, r, g) for r, g in zip(trials, goals, strict=True)]
    return sim, control, scores, actual


def collect(folder, goals, workers, seed, execution_seed, noise):
    target = case()
    session = str(uuid4())
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        steps, trials = plan(target, goals, pool, seed)
    elapsed = perf_counter() - start
    nominal = trace(Arm(target), inputs(steps, MOTOR, HZ))
    sim, control, reports, actual = execute(
        target, steps, goals, trials, execution_seed, noise
    )
    ids = {g: str(uuid4()) for g in goals}
    for i, (r, g, report) in enumerate(zip(trials, goals, reports, strict=True)):
        r.update(
            uuid=str(uuid4()),
            goal_id=ids[g],
            goal=asdict(g),
            repetition=goals[: i + 1].count(g),
            prediction=outcome(target, nominal, r, g),
            outcome=report,
        )
        print(
            f"Trial {i + 1}  {report['min_turn_deg']:.1f}°  "
            f"{report['axial_mm']} mm  {report['angle_deg']}°  "
            f"goal {report['success']}  returned {report['rest']['ready']}",
            flush=True,
        )
    meta = dict(
        session=session,
        setup_id=str(uuid4()),
        simulation=True,
        planner_seed=seed,
        execution_seed=execution_seed,
        noise_scale=noise,
        model="VFP 2026-12-20",
        planning_s=elapsed,
        simulation_s=len(steps) / FPS,
        command_hz=FPS,
        simulation_hz=HZ,
        preload_kgf=PRELOAD_KGF,
        nominal_friction=target.friction,
        execution_friction=actual.friction,
        trials=trials,
        posture_distance_mm=compare(sim, trials).tolist(),
        force_error_rms_n=float(
            np.mean((nominal["forces_n"] - sim["forces_n"]) ** 2) ** 0.5
        ),
    )
    (folder / "scene.json").write_text(json.dumps(scene_data([actual]), indent=2))
    (folder / "batch.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    np.savez_compressed(
        folder / "control.npz",
        planned_steps=steps,
        **control,
        target_n=nominal["forces_n"],
        predicted_poses=nominal["poses"],
    )
    # Simulated auxiliary contact is an evaluation label only.
    np.savez_compressed(
        folder / "execution.npz", **sim, contact_label=(sim["normal_n"] > 0.08).any(1)
    )
    print(
        f"{len(trials)} attempts  {sum(r['success'] for r in reports)} on goal  "
        f"{len(steps) / FPS:.2f} s simulated  {elapsed:.2f} s planning",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--execution-seed", type=int, default=23)
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument(
        "--goal",
        type=float,
        nargs=3,
        action="append",
        metavar=("WINDING", "AXIAL_MM", "ANGLE_DEG"),
    )
    args = parser.parse_args()
    if args.rounds < 1 or not 0 <= args.noise <= 2:
        parser.error("Use at least one round and a noise scale between 0 and 2")
    goals = tuple(Goal(*g) for g in args.goal) if args.goal else DEFAULTS
    folder = (
        ROOT
        / "data/grab-cylinder"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    )
    folder.mkdir(parents=True)
    print(folder, flush=True)
    collect(
        folder,
        goals * args.rounds,
        args.workers,
        args.seed,
        args.execution_seed,
        args.noise,
    )


if __name__ == "__main__":
    main()
