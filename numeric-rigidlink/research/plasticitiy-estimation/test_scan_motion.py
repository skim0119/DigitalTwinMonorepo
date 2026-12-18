"""Simulation-only tests for the offset scan."""

import unittest
import jax
import numpy as np
import scan_motion as m


class ScanTest(unittest.TestCase):
    def test_programming(self):
        f, side, w, u = m.inputs()
        self.assertEqual(w.shape, (98, 500, 6))
        np.testing.assert_array_equal(f[::2], f[1::2])
        np.testing.assert_array_equal(u[0], u[2])
        self.assertFalse(u[1].any())
        np.testing.assert_array_equal(u[0, ::2], u[3, 1::2])
        np.testing.assert_allclose(u[0, 0, :, 5], [26, 26, 26, 0])
        np.testing.assert_allclose(u[0, 1, :, 0], [26, 26, 17, 17])

    def test_circle(self):
        for s in (-1, 1):
            t = np.arange(1201, 2001) / 20
            z = np.asarray(m.reference(t, s))
            np.testing.assert_allclose(
                np.linalg.norm(z - [s * 20, 0], axis=1), 12, atol=1e-10
            )
            np.testing.assert_allclose(z[399], z[-1], atol=1e-10)
            np.testing.assert_allclose(m.reference(0.0, s), [0, 0])

    def test_feedback(self):
        for v in np.array([[0.2, 0.3], [-0.2, -0.1]]):
            _, u = m.feedback(
                np.zeros(6), np.zeros(2), np.zeros(2), v, np.zeros(6), 0, 0
            )
            np.testing.assert_allclose((u * m.s.C["tendon_gains"]) @ m.D, v, atol=1e-10)

    def test_small_scan(self):
        f, side, w, plans = m.inputs()

        def one(state):
            return m.scan(state, f[0], side[0], w[0, :5], 0.0, 0.0, 240)

        from unittest.mock import patch

        with patch.object(m, "DURATION", 1):
            d = jax.device_get(jax.jit(one)(m.s.blank()))
        self.assertEqual(d["tip"].shape, (20, 3))
        np.testing.assert_allclose(d["pose"][0, -1], d["tip"][-1], atol=1e-10)
        np.testing.assert_allclose(d["measured"][0, :2], w[0, 0, :2])
        self.assertLessEqual(np.abs(np.diff(d["force"], axis=0)).max(), 1.000001)
        self.assertTrue(np.isfinite(d["tip"]).all())


if __name__ == "__main__":
    unittest.main()
