"""Run with python -m experiments.compare_linearized from numeric-rigidlink."""

from copy import deepcopy

import numpy as np

from simulation import build_simulation
from solvers.linearized import LinearizedTip, tip_rollout
from solvers.rollout import branch_from, tips
from spirob.config import load_config
from spirob.paths import ROOT


def reduced_plant(config, reference, elastic):
    reduced = deepcopy(config)
    reduced["plasticity"]["plastic_rate_s_inv"] = 0.0
    reduced["plasticity"]["softening_max"] = 0.0
    if elastic:
        reduced["viscoelasticity"] = {"model": "linear"}
    model = branch_from(reference, 1, config=reduced)
    history = model.material.history.numpy().copy()
    history["reference"] = 0.0
    history["strain"] = model.state_0.joint_q.numpy().reshape(-1, 3)
    model.material.history.assign(history)
    return model


def main():
    config = load_config(ROOT / "configs/fitted/arm-v2-120826.json")
    steps = config["solver"]["substeps"]
    plant = build_simulation(config)
    horizons = np.array([1, 3, 6, 15, 30, 60])
    names = ("full", "viscoelastic", "elastic")
    errors = {(name, move): [] for name in names for move in (0.25, 1.0, 3.0)}
    for channel in range(6):
        # Carry material history through successive tendon loading and release.
        peak = np.full(6, 2.0)
        peak[channel] = 14.0
        for weight in np.linspace(0, 1, 30):
            force = 2.0 + weight * (peak - 2.0)
            plant.applied_tensions[:] = force
            plant.advance_frame()
        for operating_point in (peak, np.full(6, 2.0)):
            plant.applied_tensions[:] = operating_point
            for _ in range(15):
                plant.advance_frame()
            nominal = np.tile(operating_point, (horizons[-1], 1))
            models = (
                plant,
                reduced_plant(config, plant, False),
                reduced_plant(config, plant, True),
            )
            predictors = {}
            for name, model in zip(names, models):
                np.testing.assert_array_equal(tips(model), tips(plant))
                predictor = LinearizedTip.build(model, nominal, steps)
                np.testing.assert_array_equal(
                    predictor.predict(np.zeros(6)), tip_rollout(model, nominal, steps)
                )
                predictors[name] = predictor
            for move in (0.25, 1.0, 3.0):
                delta = np.zeros(6)
                delta[channel] = -move if operating_point[channel] > 2 else move
                reference = tip_rollout(plant, nominal + delta, steps)
                for name, predictor in predictors.items():
                    distance = np.linalg.norm(
                        predictor.predict(delta) - reference, axis=1
                    )
                    errors[name, move].append(1000 * distance[horizons - 1])
    print("model time_s move_N rms_mm max_mm")
    for (name, move), samples in errors.items():
        for frame, rms, worst in zip(
            horizons,
            np.sqrt(np.mean(np.square(samples), axis=0)),
            np.max(samples, axis=0),
        ):
            print(f"{name} {frame * plant.frame_dt:.4f} {move:g} {rms:.5f} {worst:.5f}")


if __name__ == "__main__":
    main()
