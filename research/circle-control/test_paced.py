import unittest
import numpy as np
from paced import Reflex, apply, CAP, RATE, PRELOAD


class TestPace(unittest.TestCase):
    def test_release(self):
        rng = np.random.default_rng(72)
        for _ in range(300):
            cmd, target = rng.uniform(PRELOAD, CAP, (2, 6))
            dt = rng.uniform(0.001, 0.1)
            out, nominal = apply(cmd, target, np.full(6, 0.15), dt)
            self.assertTrue(
                np.all((out >= PRELOAD) & (out <= nominal + 1e-9) & (out <= CAP))
            )
            self.assertLessEqual(abs(out - cmd).max(), RATE * dt + 1e-9)
            np.testing.assert_allclose(apply(cmd, target, 0, dt)[0], nominal)

    def test_response(self):
        net = Reflex()
        q = np.arange(6) * np.pi / 3
        gain = np.array([np.cos(q), np.sin(q), np.zeros(6)])
        cmd = np.full(6, 0.6)
        net.step(0, cmd, cmd, 0, gain)
        self.assertEqual(net.release.max(), 0)
        net.step(0.05, cmd + np.array([0.5, 0.3, 0, 0, 0, 0]), cmd, 0, gain)
        self.assertGreater(net.release.max(), 0)
        self.assertLessEqual(net.release.max(), 0.15)
