"""Low-load friction, high-load compatibility and fitted-kernel parity."""

import unittest

import numpy as np

from solvers.overdamped import OverdampedSpiRob, Presliding
from spirob.config import load_config, overdamped_parameters
from spirob.paths import ROOT


def settings():
    return overdamped_parameters(load_config(ROOT / "configs/case13.json"))


class PreslidingTests(unittest.TestCase):
    def test_spring_reverses_and_projects_onto_disk(self):
        p = Presliding(
            radius=np.ones(1),
            station=np.zeros(1),
            stiffness=np.ones((1, 2)),
            tendon_gains=np.ones(6),
            transition_n=[3, 7],
            stiffness_ratio=1,
            breakaway_gain=1,
            preload_n=0,
        )
        p.transmitted(np.ones(6), np.ones(6))
        p.set_limit(np.ones(1))
        zeros = np.zeros((1, 2))
        # At unit stiffness and compliance, the first correction is half the input.
        np.testing.assert_allclose(
            p.resist([[0.6, 0.8]], np.ones_like(zeros), zeros), [[0.3, 0.4]]
        )
        np.testing.assert_allclose(
            p.resist([[-0.3, -0.4]], np.ones_like(zeros), zeros), zeros
        )
        np.testing.assert_allclose(
            p.resist([[3.0, 4.0]], np.ones_like(zeros), zeros), [[0.6, 0.8]]
        )
        p.set_limit(np.zeros(1))
        np.testing.assert_allclose(p.resist(zeros, np.ones_like(zeros), zeros), zeros)

    def test_invalid_settings(self):
        for field, invalid in [
            ("transition_n", [4, 3]),
            ("tendon_gains", [1] * 5),
            ("breakaway_gain", 0),
            ("stiffness_ratio", -1),
            ("preload_n", -1),
        ]:
            p = settings()
            p["presliding"][field] = invalid
            with self.subTest(field=field), self.assertRaises(ValueError):
                OverdampedSpiRob(**p)

    def test_high_load_matches_original_branch(self):
        p = settings()
        full = OverdampedSpiRob(**p)
        del p["presliding"]
        reference = OverdampedSpiRob(**p)
        high = np.ones((90, 6))
        high[:, 3] = full.presliding.end + 1.0
        full.advance_frame(high)
        reference.advance_frame(high)
        np.testing.assert_allclose(full.rotation, reference.rotation, atol=1e-12)

    def test_kernel_state(self):
        try:
            import jax
        except ImportError:
            self.skipTest("Requires JAX")
        from fitting.arm_v2_model import advance, constants, initial_state

        jax.config.update("jax_enable_x64", True)
        p = settings()
        plant = OverdampedSpiRob(**p, substeps=4)
        c = constants(p)
        state = initial_state(plant.rotation.copy(), c)
        step = jax.jit(advance)
        for channel in (1, 4, 0):
            for force in np.interp(
                np.arange(170), [0, 35, 70, 100, 140, 169], [1, 3.5, 1, 20, 5, 1]
            ):
                measured = np.ones(6)
                measured[channel] = force
                plant.advance_frame(measured[None, :])
                state = step(state, measured, 1 / 240, c)
            expected = (
                plant.rotation,
                plant.material.reference,
                plant.material.strain,
                plant.material.z,
                plant.material.softening_history,
                plant.previous_closure,
                plant.stop_memory,
                np.column_stack(
                    (plant.material.sliding_direction, plant.presliding.moment)
                ),
            )
            for actual, ref in zip(state, expected):
                np.testing.assert_allclose(actual, ref, atol=1e-9, rtol=1e-7)
