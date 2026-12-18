"""Numerical checks for the paired common-motion experiment."""

import unittest

import jax
import jax.numpy as j
import numpy as np

import strong_probe as p


class ProbeTests(unittest.TestCase):
    def test_schedule(self):
        force = p.command(33)
        self.assertEqual(force.shape, (6, 24000, 6))
        self.assertTrue(np.all(force >= 0))
        np.testing.assert_allclose(force[:, 239, :], 33 * p.l.SINGLE)
        np.testing.assert_allclose(
            force[:, 5039, :], 33 * np.roll(p.l.SINGLE, 3, axis=0)
        )
        self.assertFalse(force[:, 9599:].any())
        np.testing.assert_allclose(force.sum((1, 2)) / 240, 2 * 33 * 19)

    def test_rotation(self):
        x = np.array([[0.1, 0.8, 0.4], [-0.2, 0.3, 0.7]])
        q = np.asarray(p.k.exp(j.asarray(x)))
        np.testing.assert_allclose(p.angle2(q, -q), 0, atol=1e-15)
        np.testing.assert_allclose(
            p.angle2(q, q[::-1]),
            np.sum(
                np.rad2deg(p.k.log(p.k.product(p.k.inverse(q), q[::-1]))) ** 2, axis=1
            ),
        )
        np.testing.assert_allclose(
            p.relative(q[:, None], q[None]),
            p.k.product(p.k.inverse(q[:, None]), q[None]),
            atol=1e-12,
        )

    def test_reference_assignment(self):
        baseline = p.s.blank()
        donor = list(baseline)
        donor[1] = p.k.exp(j.full((19, 3), 0.005))
        swapped = p.swap(baseline, donor)
        np.testing.assert_allclose(swapped[2], -0.005, atol=1e-12)
        for idx in [0, 3, 4, 5, 6, 7]:
            np.testing.assert_array_equal(swapped[idx], baseline[idx])

    def test_full_and_frozen_rollouts(self):
        state = jax.vmap(lambda _: p.s.blank())(j.arange(2))
        force = p.command(33)
        result = jax.device_get(
            p.batch(state, np.ones((2, 5)), np.array([0, 1]), np.zeros(2, int), force)
        )
        self.assertEqual(result["q"].shape, (2, 500, 4))
        self.assertGreater(result["peak"][0].max(), 1)
        self.assertGreater(result["bend"][0].max(), 0)
        self.assertEqual(result["bend"][1].max(), 0)
        self.assertEqual(np.abs(result["final"][1]).max(), 0)
        self.assertGreater(result["clearance"].min(), 0)
        (_, path, rho), poses = p.s.rollout(
            p.s.blank(), j.asarray(force[0]), p.l.model(np.ones(5))
        )
        np.testing.assert_allclose(result["pos"][0], poses[:, -1, :3], atol=1e-7)
        np.testing.assert_allclose(p.k.log(result["q"][0]), poses[:, -1, 3:], atol=1e-8)
        self.assertLessEqual(result["peak"][0].max(), float(rho) + 1e-10)


if __name__ == "__main__":
    unittest.main()
