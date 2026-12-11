"""Bayesian filter over possible prior tendon pulls, with an off-grid truth."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np

from study import (
    STATIONS,
    ZERO,
    constant,
    evaluate,
    metrics,
    plant,
    probe_sequence,
    pulse,
    rotation_log,
    set_reference,
)


def conditioned(spec):
    channel, force = spec
    loaded = plant()
    loaded.advance_frame(constant(np.eye(6)[channel] * force, 16))
    # Re-clamp straight and let transient memory relax in the fixture.
    # Isolate the retained plastic reference. Other histories start at defaults.
    arm = plant()
    set_reference(arm, rotation_log(loaded.material.reference))
    return arm


def advance(particle, block):
    particle.advance_frame(block)
    return particle


def score_reference_shape(candidate):
    arm, channel, force = candidate
    arm.advance_frame(pulse(channel, force))
    # Stress-free geometry is a terminal surrogate. The true verification retains
    # gravity and the full material state throughout the long zero-load dwell.
    arm.rotation = arm.material.reference.copy()
    arm.update_kinematics()
    rest, shape = metrics(arm)
    return (rest / 0.05) ** 2 + (shape / 2) ** 2, channel, force


def main(reference_shape):
    rng = np.random.default_rng(23)
    truth = conditioned((1, 38))
    print("initial rest deg, shape mm", metrics(truth), flush=True)
    specs = [(i, force) for i in range(6) for force in (32, 40)]
    with ProcessPoolExecutor(4) as pool:
        bank = list(pool.map(conditioned, specs))
        log_weights = np.zeros(len(bank))
        weights = np.ones(len(bank)) / len(bank)

        def observe(block):
            nonlocal bank, weights
            bank = list(pool.map(advance, bank, [block] * len(bank)))
            truth.advance_frame(block)
            sample = truth.ends[STATIONS] * 1000 + rng.normal(0, 0.5, (3, 3))
            predictions = np.array([p.ends[STATIONS] * 1000 for p in bank])
            forecast = np.average(predictions, weights=weights, axis=0)
            innovation = np.sqrt(np.mean(np.sum((forecast - sample) ** 2, axis=1)))
            log_weights[:] -= 0.5 * np.sum(
                ((predictions - sample) / 0.5) ** 2, axis=(1, 2)
            )
            weights = np.exp(log_weights - log_weights.max())
            weights /= weights.sum()
            return innovation

        for block in probe_sequence():
            observe(block)
        print("4 s MAP", specs[np.argmax(weights)], "weight", max(weights), flush=True)
        # Forecast each fresh diagnostic endpoint before its likelihood update.
        consecutive = 0
        for k in range(10):
            error = observe(constant(np.eye(6)[k % 6] * (4 if k % 2 else 0), 4))
            consecutive = consecutive + 1 if max(weights) >= 0.9 and error <= 1.5 else 0
            if consecutive == 2:
                break
        print(
            "diagnostic time s",
            4 + (k + 1) * 4,
            "MAP",
            specs[np.argmax(weights)],
            "weight",
            max(weights),
            "innovation mm",
            error,
            flush=True,
        )
        if consecutive < 2:
            print("Unresolved prior; parking gate closed.")
            return
        passive = deepcopy(truth)
        elapsed = 0
        for epoch in range(2):
            twin = bank[np.argmax(weights)]
            candidates = [(twin, 0, 0)] + [
                (twin, i, f) for i in range(6) for f in (24, 32, 40)
            ]
            score = score_reference_shape if reference_shape else evaluate
            _, ch, f = min(pool.map(score, candidates))
            error = observe(pulse(ch, f))
            elapsed += 32
            print(
                "epoch",
                epoch + 1,
                "selected",
                ch,
                f,
                "state",
                metrics(truth),
                flush=True,
            )
            if max(weights) < 0.9 or error > 1.5:
                print("Prediction gate closed after parking action.")
                break
        truth.advance_frame(constant(ZERO, 120))
        passive.advance_frame(constant(ZERO, 120 + elapsed))
        print("final controlled", metrics(truth), "passive", metrics(passive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-shape",
        action="store_true",
        help="Score the stress-free shape at the end of each candidate pulse",
    )
    main(parser.parse_args().reference_shape)
