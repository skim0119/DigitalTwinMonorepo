"""Local checks for task costs. No hardware or training data needed."""

import unittest

import jax
import numpy as np
import task_metric as tm
import task_refine as tf
import task_trials as tt


class Checks(unittest.TestCase):
    def test_differentiable_zero(self):
        np.testing.assert_allclose(
            tm.chain(tm.j.zeros(57)), np.tile(np.eye(3), (1, 19)), atol=1e-12
        )

    def test_full_integrator(self):
        state = tm.s.blank()
        p = tm.j.zeros(57)
        u = tm.j.asarray(tm.sp.command(33)[0, :480])
        v = tm.j.asarray(np.random.default_rng(41).normal(size=57))
        q, tan = jax.jit(tm.tangent)(state, p, u, v)
        assert np.isfinite(tan).all()
        val = jax.jit(tm.response)
        h = 1e-7
        fd = tm.body(q, (val(state, p + h * v, u) - val(state, p - h * v, u)) / (2 * h))
        np.testing.assert_allclose(tan, fd, atol=2e-6, rtol=2e-6)

    def test_plan_batches(self):
        from unittest.mock import patch

        n = tt.N

        def trial(st, f):
            assert len(st[0]) == len(f)
            return np.zeros((len(f), len(tt.A), 57))

        x = np.zeros((tt.E * n, tt.ad.M, 233))
        x[:, :, 228:] = 1
        reset = tt.ad.decode(np.zeros(((len(tt.PLANNERS) - tt.E) * n, 233)))
        args = (x, reset, np.zeros((n, 57)), *([np.eye(57)] * 3))
        with patch.object(tt, "candidates", trial):
            for first in [True, False]:
                val, _ = tt.plan(*args, first=first)
                self.assertEqual(val.shape, (len(tt.PLANNERS) * n, len(tt.A)))

    def test_step_refinement(self):
        np.testing.assert_allclose(
            tf.commands(480)[:, 1::2], tm.sp.command(33), atol=1e-11
        )
        np.testing.assert_allclose(
            tf.commands(960)[:, 3::4], tm.sp.command(33), atol=1e-11
        )
        init = tm.s.blank()
        cmd = tm.j.asarray(tm.sp.command(33)[0])
        expected = jax.jit(tm.response)(init, tm.j.zeros(57), cmd)
        observed, _ = jax.jit(lambda st, u: tf.simulate(st, u, 240))(init, cmd)
        np.testing.assert_allclose(observed, expected, atol=1e-9)

    def test_metric(self):
        rng = np.random.default_rng(29)
        z = rng.normal(size=(2, 6, 500, 3, 57))
        x = rng.normal(size=(2, 1, 57))
        _, _, m = tm.metrics(z)
        values = np.einsum("bdtij,bj->bdti", z, x[:, 0])
        squares = np.square(values).sum(-1)
        answer = 0.5 * (squares[:, :, :200].mean((1, 2)) + squares[:, :, -1].mean(1))
        np.testing.assert_allclose(tt.scores(x, m)[:, 0], answer)
        w = tt.bounded(z)
        ev = np.linalg.eigvalsh(w)
        self.assertLess(ev.max(), 19 + 1e-9)
        self.assertGreater(ev.min(), -1e-10)
        np.testing.assert_allclose(tt.bounded(z / 100), m / 1e4, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
