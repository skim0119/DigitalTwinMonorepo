"""Check native batching against independent Newton worlds."""

import unittest
from copy import deepcopy

import numpy as np

from fitting.batch import Batch
from simulation import build_simulation
from solvers.rollout import branch_from, tips
from spirob.config import load_config
from spirob.paths import CONFIGS


class MaterialKernelTests(unittest.TestCase):
    def test_history_and_batched_rollout(self):
        for name in ("maxwell", "case13", "fractional", "newton-plastic"):
            with self.subTest(name=name):
                cfg = load_config(CONFIGS / (name + ".json"))
                cfg["solver"]["substeps"] = 12
                a = build_simulation(cfg)
                a.applied_tensions[0] = 2
                a.advance_frame()
                b = branch_from(a, 3)
                b.applied_tensions[1, 1] = 3
                a.advance_frame()
                b.advance_frame()
                np.testing.assert_allclose(
                    tips(b)[[0, 2]], np.repeat(tips(a), 2, axis=0), atol=1e-7
                )
                self.assertGreater(np.linalg.norm(tips(b)[0] - tips(b)[1]), 1e-7)
                self.assertGreater(
                    np.linalg.norm(a.material.history.numpy()["memory"]), 0.0
                )
                a.reset()
                self.assertFalse(a.material.history.numpy()["memory"].any())

    def test_batched_loss_matches_independent_candidates_and_trials(self):
        cfg = load_config(CONFIGS / "case13.json")
        cfg["solver"]["substeps"] = 8
        other = deepcopy(cfg)
        other["elasticity"]["youngs_modulus_pa"] *= 2
        other["solver"]["joint_damping"] = 0.1

        def trial(force, n):
            return dict(
                indices=np.array([19]),
                time=np.arange(n) / 60.0,
                initial=np.zeros((19, 3)),
                offset=np.zeros((1, 3)),
                mount=np.array([[0, 0, 0, 1]]),
                pos=np.tile([0.0, 0.0, -262.43], (n, 1, 1)),
                ori=np.tile([0.0, 0.0, 0.0, 1.0], (n, 1, 1)),
                weights=np.ones((n, 1, 2)),
                loads=np.tile([force, 0, 0, 0, 0, 0], (n, 1)),
            )

        trials = [trial(2.0, 4), trial(8.0, 6)]
        batch = Batch(cfg, trials, 2)
        batch.launch([cfg, other])
        actual = batch.result()
        self.assertTrue(np.isfinite(actual).all())
        self.assertFalse(np.allclose(actual[0], actual[1]))
        for w, c in enumerate((cfg, other)):
            for j, t in enumerate(trials):
                single = Batch(c, [t], 1)
                single.launch([c])
                np.testing.assert_allclose(
                    actual[w, j], single.result()[0, 0], rtol=2e-5, atol=1.0e-7
                )
        batch.launch([other, cfg])
        np.testing.assert_allclose(actual[::-1], batch.result(), rtol=2e-5, atol=1e-7)
