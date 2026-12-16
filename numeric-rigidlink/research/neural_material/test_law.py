"""Run with python -m unittest test_law after building the C++ kernel."""

import unittest
from pathlib import Path
import tempfile
import json
import jax
import numpy as np
from engine import Trial, groups
from law import features, multipliers
from evaluate import reduce_table, METRICS

jax.config.update("jax_enable_x64", True)


class MaterialTests(unittest.TestCase):
    def test_rotated_features(self):
        rng = np.random.default_rng(12)
        bend = rng.normal(0, 0.1, (19, 2))
        z = rng.normal(0, 0.1, (2, 19, 3))
        peak = np.linalg.norm(bend, axis=1)
        args = peak, np.linspace(0, 1, 19), np.linspace(4, 30, 19)
        ref = features(bend, z, *args)
        rot = np.array([[0.6, -0.8], [0.8, 0.6]])
        z[:, :, :2] = z[:, :, :2] @ rot
        np.testing.assert_allclose(features(bend @ rot, z, *args), ref, atol=1e-12)

    def test_bounded_positive(self):
        x = np.random.default_rng(1).normal(size=(37, 6))
        for hidden in (False, True):
            theta = np.random.default_rng(3).normal(size=33) * 15
            values = np.array(multipliers(x, theta, hidden))
            self.assertTrue(np.all(abs(values - 1) <= [0.6, 0.8, 0.65]))
            theta[21:] = 0
            np.testing.assert_array_equal(
                multipliers(x, theta, hidden), np.ones((37, 3))
            )

    def test_causal_rollout(self):
        with tempfile.TemporaryDirectory() as tmp:
            init = np.r_[
                np.tile([0, 0, 0, 1], 19), np.tile([0, 0, 0, 0, 0, 0, 1], 2), 10, 18
            ]
            rows = np.zeros((151, 25))
            rows[:, 0] = np.arange(len(rows)) / 30
            rows[:, 1:7] = 1
            rows[:, 1] = np.interp(
                rows[:, 0], [0.0, 1.0, 2.0, 4.0, 5.0], [1, 3, 1, 14, 1]
            )
            for j in (7, 16):
                rows[:, j + 6 : j + 9] = 1.0
            np.savez(Path(tmp) / "toy.npz", init=init, rows=rows, p0=np.zeros((2, 3)))
            trial = Trial(Path(tmp), "toy")
            ref = trial.rollout("frozen", np.zeros(33))[1]
            for law in ("affine", "neural"):
                np.testing.assert_allclose(
                    trial.rollout(law, np.zeros(33))[1], ref, atol=1e-10
                )
            theta = np.random.default_rng(5).normal(size=33) * 0.4
            nn = trial.rollout("neural", theta)[1]
            self.assertGreater(abs(nn - ref).max(), 1.0e-4)
            trial.rows[:, 7:] = 42.0
            np.testing.assert_array_equal(trial.rollout("neural", theta)[1], nn)
            trial.rows[100:, 1:7] = 1.0
            np.testing.assert_array_equal(
                trial.rollout("neural", theta)[1][:99], nn[:99]
            )

    def test_grouping(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fit = [f"run{i}" for i in range(1, 6)] + ["a"]
            (tmp / "final-settings.json").write_text(json.dumps(dict(train=fit)))
            (tmp / "quality.csv").write_text(
                "name,filename\na,gentle-stair-a\nb,gentle-stair-b\nc,gentle-rates-c\n"
            )
            d = groups(tmp)
            self.assertEqual(d["b"][0], "repeat")
            self.assertEqual(d["c"][0], "validation")
            self.assertEqual(d["run6"][0], "validation")
            self.assertEqual(d["raw6-1"][0], "repeat")
            self.assertFalse(
                {q[2] for q in d.values() if q[0] == "train"}
                & {q[2] for q in d.values() if q[0] == "validation"}
            )

    def test_equal_protocol_weight(self):
        rows = [
            dict(law="a", protocol=k, **{m: v for m in METRICS})
            for k, v in [("A", 1.0), ("A", 3.0), ("B", 8.0)]
        ]
        result = reduce_table(reduce_table(rows, ["law", "protocol"]), ["law"])
        self.assertEqual(result[0]["tip_mm"], 5.0)


if __name__ == "__main__":
    unittest.main()
