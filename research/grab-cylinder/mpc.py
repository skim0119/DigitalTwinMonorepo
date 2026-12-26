"""Compare fixed targets and receding-horizon tracking on a separate execution twin."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from time import perf_counter

import numpy as np

import cylinder_r20
from batch import K, SCALE, Servo, interpolate
from goals import BASE, FPS, WARM, forces, limits, predict_map, trace
from plant import Arm, LENGTHS, RADII
from policy import MAPPING, MAX_TENDON_FORCE_N, checked_rates
from preview import frames, preload
from rig_plan import rest_fit, scene
from spirob.twin_config import load_settings
from target import ROOT
from task import INDICES
from trajectory import Motion, assess, feasible

MOCAP = load_settings(ROOT / "digital-twin/settings.json")["mocap"]
LAG = int(np.ceil(MOCAP["latency_s"] * FPS))
INTERVAL = 12
HORIZON = 48
LAYOUTS = {
    "all": INDICES,
    "tip": INDICES[-1:],
    **{f"L{n}": [link, INDICES[-1]] for n, link in enumerate(INDICES[:-1], 1)},
}


def markers(poses, indices):
    return poses[:, indices, :3] * 1000


class Observer:
    """Maintain alternative plastic histories using only tension and marker readings."""

    def __init__(self, target, indices, initial_mm, fit):
        self.indices = indices
        names = {str(i): i for i in indices}
        bends, _ = rest_fit(
            dict(marker_links=names),
            dict(markers_mm=dict(zip(names, initial_mm, strict=True))),
        )
        self.bank = []
        for scale in (0.0, 1.0, 1.75):
            for slip in (-0.01, 0.0, 0.01):
                model = Arm(
                    replace(target, friction=target.friction * (1 + slip)), fit=fit
                )
                model.reset_curved(bends * scale)
                self.bank.append(model)
        self.residual = np.zeros(len(self.bank))
        self.previous = np.zeros(6)

    def estimate(self, measured_n, delayed_mm):
        """Predict to the present, score each branch at the capture time."""
        observed = measured_n.clip(0, MAX_TENDON_FORCE_N)
        f = interpolate(observed, self.previous)
        self.previous = observed[-1]
        for i, model in enumerate(self.bank):
            pose, _ = model.advance(f, K)
            error = markers(pose, self.indices)[len(pose) - LAG - 1] - delayed_mm
            self.residual[i] = 0.3 * self.residual[i] + 0.7 * np.mean(
                np.sum(error**2, axis=1)
            )
        best = int(self.residual.argmin())
        return self.bank[best], float(np.sqrt(self.residual[best]))


def alternatives(timeline, start, end, free, nominal, amplitude):
    """Small pulses on each motor, with a continuous return to the shifted plan."""
    segment = timeline[start:end]
    yield segment
    width = min(free, end) - start
    if width < 4:
        return
    window = np.sin(np.pi * np.arange(1, width + 1) / width) ** 2
    for j in range(6):
        for sign in (-1, 1):
            offset = np.rint(window * sign * amplitude / SCALE)
            trial = segment.copy()
            ref = nominal[start : start + width, j]
            limit = round(2 / SCALE)
            trial[:width, j] = np.maximum(
                round(BASE / SCALE),
                np.clip(segment[:width, j] + offset, ref - limit, ref + limit),
            )
            if not np.array_equal(trial, segment):
                yield trial


def refine(pool, estimate, timeline, nominal, start, free, reference, hold, cfg, geom):
    """Shoot from the estimated state. Retain a feasible tail as the next warm start."""
    end = min(start + HORIZON, len(timeline))
    history = np.vstack((WARM, timeline[:start]))
    target = reference["poses"][start:end, :, :3]
    use = hold[start:end]

    def cost(segment, sim=None):
        try:
            checked_rates(np.vstack((history, segment, timeline[end:])))
            if sim is None:
                sim = trace(estimate.fork(), forces(segment, history), K)
            if not limits(sim)["admissible"]:
                return np.inf
            margins = {}
            if cfg["cylinder"] == cylinder_r20.NAME or "r20_side_z_mm" in cfg:
                cylinder_r20.check_path(sim["poses"], geom, cfg, RADII, margins=margins)
            # Track the full arm, with extra weight on the more mobile distal links.
            distance = np.sum(((sim["poses"][:, :, :3] - target) * 1000) ** 2, axis=2)
            score = np.mean(distance) + np.mean(distance[:, -5:])
            score += 2 * max(0, 2 - min(margins.values(), default=2)) ** 2
            if use.any():
                ref = reference["turn_deg"][start:end][use]
                lost = np.maximum(0, abs(ref) - np.sign(ref) * sim["turn_deg"][use])
                links = reference["active"][start:end][use].sum(1) - sim["active"][
                    use
                ].sum(1)
                score += np.mean(0.02 * lost**2 + 5 * np.maximum(0, links))
                score += 0.02 * lost.max() ** 2 + 5 * max(0, links.max())
            delta = (segment - nominal[start:end]) * SCALE
            return float(score + 0.5 * np.mean(np.sum(delta**2, axis=1)))
        except (ValueError, RuntimeError, FloatingPointError):
            return np.inf

    # A small change at a loaded link can open a contact. Use finer pulses
    # while entering and maintaining the hold than during free movement.
    candidates = list(
        alternatives(timeline, start, end, free, nominal, 0.2 if use.any() else 0.65)
    )
    scores = list(
        predict_map(pool, estimate, candidates, lambda s: forces(s, history), cost, K)
    )
    best = int(np.argmin(scores))
    # In simulation continue the prior trajectory if every forecast failed.
    timeline[start:end] = candidates[best]
    return dict(
        tick=start,
        changed=bool(best),
        no_feasible_forecast=not np.isfinite(scores[best]),
    )


def compare(
    cfg,
    geom,
    trial,
    workers,
    *,
    seed=19,
    indices=INDICES,
    progress=lambda message: None,
):
    """Matched disturbances, identical tension servo, no access to the true plant state."""
    target = scene(cfg, geom)
    motion = Motion.from_trial(trial)
    nominal = motion.steps()
    fit = trial.get("fit", "vfp")
    reference = trace(preload(target, fit), forces(nominal, WARM), K)
    free = int(motion.ticks[-2])
    hold = (np.arange(len(nominal)) >= trial["hold"]) & (
        np.arange(len(nominal)) < trial["release"]
    )
    rng = np.random.default_rng(seed)
    initial = np.zeros((len(LENGTHS) - 1, 3))
    initial[:, :2] = rng.normal(0, 0.002, 2)
    plant = replace(target, friction=target.friction * 1.0075)
    n = len(nominal) + len(WARM)
    # Draw every marker even for a sparse fit so the same seed gives the
    # same noisy tip reading across layouts. Score against all four below.
    noise = 1000 * rng.normal(0, MOCAP["position_noise_std_m"], (n, len(INDICES), 3))
    noise = noise[:, [INDICES.index(i) for i in indices]]

    def execute(pool):
        actual = Arm(plant, fit=fit)
        actual.reset_curved(initial)
        servo = Servo(n, np.random.default_rng(seed + 1))
        pose, _ = actual.advance(servo.advance(WARM), K)
        timeline = nominal.copy()
        decisions, chunks = [], []
        sensor = markers(pose, indices)[-LAG - 1] + noise[len(WARM) - LAG - 1]
        if pool:
            observer = Observer(target, indices, sensor, fit)
        previous = 0
        for start in range(0, len(timeline), INTERVAL):
            if pool and start < free:
                if start % (5 * INTERVAL) == 0:
                    progress(
                        f"Tracking in the twin · {start / FPS:.1f} of {free / FPS:.1f} s"
                    )
                begin = perf_counter()
                estimate, err = observer.estimate(
                    servo.sensed[previous : servo.tick], sensor
                )
                previous = servo.tick
                step = refine(
                    pool,
                    estimate,
                    timeline,
                    nominal,
                    start,
                    free,
                    reference,
                    hold,
                    cfg,
                    geom,
                )
                decisions.append(
                    dict(
                        **step,
                        residual_mm=err,
                        solve_ms=1000 * (perf_counter() - begin),
                    )
                )
            applied = servo.advance(timeline[start : start + INTERVAL])
            part = trace(actual, applied)
            chunks.append(part)
            if servo.tick < n:
                sensor = (
                    markers(part["poses"][K - 1 :: K], indices)[-LAG - 1]
                    + noise[servo.tick - LAG - 1]
                )
        checked_rates(servo.issued)
        checked_rates(np.vstack((WARM, timeline)))
        sim = {key: np.concatenate([part[key] for part in chunks]) for key in chunks[0]}
        report = assess(plant, sim, trial, trial["goal"], cfg, geom)
        errors = markers(sim["poses"][K - 1 :: K], INDICES) - markers(
            reference["poses"], INDICES
        )
        rms = float(np.sqrt(np.mean(np.sum(errors**2, axis=2))))
        return dict(
            prediction=report,
            feasible=feasible(report),
            rms_mm=rms,
            frames=frames(sim["poses"], trial),
            decisions=decisions,
            targets_n=(timeline[:, MAPPING] * SCALE).round(6).tolist(),
            issued_steps=servo.issued[len(WARM) :].astype(int).tolist(),
            measured_n=servo.sensed[len(WARM) :].round(6).tolist(),
        )

    progress("Replaying with motor scatter and a different resting shape")
    fixed = execute(None)
    with ThreadPoolExecutor(workers) as pool:
        mpc = execute(pool)
    return dict(
        seed=seed,
        fit=fit,
        marker_links=indices,
        score_links=INDICES,
        lag_ticks=LAG,
        interval_ticks=INTERVAL,
        horizon_ticks=HORIZON,
        friction_scale=1.0075,
        initial_bend_rad=initial[0].tolist(),
        fixed=fixed,
        mpc=mpc,
    )
