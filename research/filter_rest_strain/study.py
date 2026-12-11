"""Reduced initial-state filter and unloaded parking experiments on the fitted plant."""

from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "numeric-rigidlink"))
from rotations import inverse, product, rotation_exp, rotation_log  # noqa: E402
from solvers.overdamped import OverdampedSpiRob  # noqa: E402
from spirob.config import load_config, overdamped_parameters  # noqa: E402

CONFIG = load_config(ROOT / "numeric-rigidlink/configs/fitted/arm-v2-120826.json")
HZ = CONFIG["solver"]["output_hz"] * CONFIG["solver"]["substeps"]
STATIONS = [2, 10, -1]
ZERO = np.zeros(6)


def plant(coeff=None):
    arm = OverdampedSpiRob(
        **overdamped_parameters(CONFIG), substeps=CONFIG["solver"]["substeps"]
    )
    if coeff is not None:
        x = np.linspace(0, 1, len(arm.rotation))
        basis = np.column_stack((1 - x, x**3))
        angles = np.zeros_like(arm.material.strain)
        angles[:, :2] = np.radians(basis @ np.asarray(coeff).reshape(2, 2))
        set_reference(arm, angles)
    return arm


def set_reference(arm, angles):
    arm.material.reference = rotation_exp(angles)
    arm.material.strain = rotation_log(
        product(inverse(arm.material.reference), arm.rotation)
    )


def replay(arm, blocks, stations):
    poses = []
    for forces in blocks:
        arm.advance_frame(forces)
        poses.append(arm.ends[stations].copy() * 1000)
    return np.array(poses)


def constant(force, seconds):
    return np.tile(force, (round(seconds * HZ), 1))


def sensitivities(blocks, stations):
    nominal = replay(plant(), blocks, stations)
    delta = 0.1  # degrees
    columns = [replay(plant(axis * delta), blocks, stations) for axis in np.eye(4)]
    return nominal, (np.stack(columns, axis=-1) - nominal[..., None]) / delta


def condition(nominal, jac, observations, sigma_mm):
    """Recursive Bayesian linear regression on trajectory sensitivities."""
    dimensions = jac.shape[-1]
    precision = np.eye(dimensions) / 4**2
    rhs = np.zeros(dimensions)
    estimates = []
    for h, residual in zip(jac, observations - nominal):
        valid = np.isfinite(residual.ravel())
        h = h.reshape(-1, dimensions)[valid]
        precision += h.T @ h / sigma_mm**2
        rhs += h.T @ residual.ravel()[valid] / sigma_mm**2
        estimates.append(np.linalg.solve(precision, rhs))
    return np.array(estimates), np.sqrt(np.diag(np.linalg.inv(precision)))


def identify(blocks, observations, stations, sigma_mm):
    return condition(*sensitivities(blocks, stations), observations, sigma_mm)


def metrics(arm):
    angles = rotation_log(arm.material.reference)
    rest_deg = np.degrees(np.sqrt(np.mean(np.sum(angles**2, axis=1))))
    straight = np.column_stack((np.zeros((len(arm.length), 2)), -np.cumsum(arm.length)))
    shape_mm = 1000 * np.max(np.linalg.norm(arm.ends - straight, axis=1))
    return float(rest_deg), float(shape_mm)


def pulse(channel, force):
    load = np.eye(6)[channel] * force
    return np.vstack(
        (
            np.linspace(ZERO, load, HZ),
            constant(load, 14),
            np.linspace(load, ZERO, HZ),
            constant(ZERO, 16),
        )
    )


def evaluate(candidate):
    arm, channel, force = candidate
    arm.advance_frame(pulse(channel, force))
    rest, shape = metrics(arm)
    return (rest / 0.05) ** 2 + (shape / 2) ** 2, channel, force


def probe_sequence():
    actions = [(0, 0), (0, 4), (0, 0), (2, 4), (2, 0), (4, 4), (4, 0), (0, 0)]
    return [constant(np.eye(6)[i] * f, 0.5) for i, f in actions]


def benchmark(seed, workers):
    rng = np.random.default_rng(seed)
    # The truth has a localized distal component outside the four fitted modes.
    truth = plant([0.5, -0.4, 2.1, -2.8])
    angles = rotation_log(truth.material.reference)
    angles[:, 0] += np.radians(0.7) * np.exp(
        -(((np.arange(len(angles)) - 15) / 2) ** 2)
    )
    set_reference(truth, angles)
    probes = probe_sequence()
    obs = replay(truth, probes, STATIONS)
    obs_noisy = obs + rng.normal(0, 0.5, obs.shape)
    estimates, std = identify(probes, obs_noisy, STATIONS, 0.5)
    twin = plant(estimates[-1])
    blind = plant()
    for arm in (twin, blind):
        replay(arm, probes, STATIONS)
    holdout = [constant(np.eye(6)[1] * f, 0.5) for f in [3, 6, 3, 0]]
    actual = replay(truth, holdout, STATIONS)
    for name, arm in [("zero", blind), ("filtered", twin)]:
        prediction = replay(arm, holdout, STATIONS)
        print(name, "held-out marker RMS mm", marker_rms(prediction - actual))
    print("initial coefficients deg", estimates[-1], "conditional SD deg", std)
    print(
        "initial rest reconstruction RMS deg",
        np.degrees(
            np.sqrt(
                np.mean(
                    np.sum(
                        (angles - rotation_log(plant(estimates[-1]).material.reference))
                        ** 2,
                        axis=1,
                    )
                )
            )
        ),
    )
    passive = deepcopy(truth)
    history = probes + holdout
    measured = list(obs_noisy) + list(actual + rng.normal(0, 0.5, actual.shape))
    with ProcessPoolExecutor(workers) as pool:
        for epoch in range(2):
            choices = [(twin, 0, 0)] + [
                (twin, i, f) for i in range(6) for f in (24, 40)
            ]
            _, channel, force = min(pool.map(evaluate, choices))
            command = pulse(channel, force)
            for arm in (truth, twin):
                arm.advance_frame(command)
            print(
                "round",
                epoch + 1,
                "model channel",
                channel,
                "force N",
                force,
                "true (rest RMS deg, max shape mm)",
                metrics(truth),
                "predicted",
                metrics(twin),
                flush=True,
            )
            if epoch == 0:
                history = history + [command]
                measured.append(
                    truth.ends[STATIONS] * 1000 + rng.normal(0, 0.5, (3, 3))
                )
                estimates, _ = identify(history, np.array(measured), STATIONS, 0.5)
                twin = plant(estimates[-1])
                replay(twin, history, STATIONS)
    passive.advance_frame(constant(ZERO, 64))
    print("passive at matched time", metrics(passive))
    for arm in (truth, passive):
        arm.advance_frame(constant(ZERO, 120))
    print(
        "after additional 120 s at zero N: controlled",
        metrics(truth),
        "passive",
        metrics(passive),
    )


def marker_rms(errors):
    return np.sqrt(np.nanmean(np.sum(errors**2, axis=-1), axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    np.set_printoptions(precision=3)
    benchmark(args.seed, args.workers)
