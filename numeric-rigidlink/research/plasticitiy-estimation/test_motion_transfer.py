"""Check source parity and the frozen transfer rules."""

import unittest
import numpy as np
import motion_transfer as m
import reversal_transfer as r


class TransferTests(unittest.TestCase):
    def test_reference(self):
        demand, goal = m.paths()
        sec = np.arange(301) / 5 - 20 + 0.13
        ref = m.q.ref
        import jax

        np.testing.assert_allclose(
            demand[0], jax.vmap(lambda t: ref(t, 1.0, 20))(sec), atol=1e-11
        )
        np.testing.assert_allclose(
            goal[5], goal[0] @ m.rotation(np.pi / 3).T, atol=1e-10
        )
        np.testing.assert_allclose(goal[:, 399], goal[:, 799], atol=1e-10)
        self.assertEqual(len(m.schedule()[1]), 30)

    def test_sensor_rotation(self):
        y = np.random.default_rng(4).normal(size=(12, 30, 3, 6))
        np.testing.assert_allclose(
            m.local(m.local(y, np.pi / 3), -np.pi / 3), y, atol=1e-12
        )

    def test_source_replay(self):
        import jax

        demand, _ = m.paths()
        x = jax.tree.map(lambda v: v[None], m.t.s.blank())
        data = (x, np.ones((1, 5)), np.ones(1), np.zeros((1, 300, 6)), 240)
        old = m.q.task(*data, servo=m.t.servo(1))
        new = m.q.task(*data, servo=m.t.servo(1), targets=demand[:1])
        for key in ("axis", "pos", "final"):
            np.testing.assert_allclose(old[key], new[key], atol=1e-8, rtol=1e-8)

    def test_rotations(self):
        rng = np.random.default_rng(9)
        actual = np.asarray(m.k.exp(rng.normal(size=(8, 15, 3))))
        nominal = np.asarray(m.k.exp(rng.normal(size=(15, 3))))
        for world in (False, True):
            delta = r.residual(actual, nominal, world)
            out = r.compose(delta, nominal, world)
            np.testing.assert_allclose(abs((out * actual).sum(-1)), 1.0, atol=1e-10)
        np.testing.assert_array_equal(r.inputs()[2], r.inputs()[0][::-1])


if __name__ == "__main__":
    unittest.main()
