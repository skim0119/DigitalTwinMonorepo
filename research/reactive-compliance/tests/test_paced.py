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


class TimedTest(unittest.TestCase):
    def test_short_pulse(self):
        from timed_reflex import TimedReflex

        net = TimedReflex()
        cmd = np.full(6, 0.55)
        events = 0
        peak = 0
        for i in range(140):
            loads = cmd.copy()
            if 4 <= i <= 15:
                loads[:2] += 0.25
            events += int(net.step(i * 0.05, loads, cmd, 0, None)["event"])
            peak = max(peak, net.release.max())
        self.assertEqual(events, 1)
        self.assertAlmostEqual(peak, 0.15)
        self.assertEqual(net.release.max(), 0.0)

    def test_dual_integer_join(self):
        from timed_reflex import Candidate, TimedReflex

        net = Candidate(dual=True)
        cmd = np.full(6, 5.0)
        net.step(cmd, cmd)
        for k, voltage in enumerate([1760, 0]):
            _, spikes, _, _ = net.step(cmd + 0.38, cmd)
            np.testing.assert_array_equal(net.v, np.full(6, voltage))
            self.assertEqual(spikes.sum(), 6 * k)
        self.assertTrue((net.dendrite == 560).all())
        self.assertFalse(net.step(cmd + 0.38, cmd)[0].any())
        net = TimedReflex(dual=True)
        with self.assertRaises(ValueError):
            net.net.step(cmd, cmd, send=lambda x: x)
        for i in range(160):
            y = cmd / 9.80665
            data = net.step(i * 0.05, y + (0.1 if 3 <= i <= 12 else 0), y, 0, None)
            self.assertEqual(len(data["dendrite"]), 6)
            self.assertTrue(np.all((net.release >= 0) & (net.release <= .15)))
            if i == 12:
                self.assertAlmostEqual(net.release.max(), .15)
        self.assertFalse(net.release.any())


class CircleSettingsTest(unittest.TestCase):
    def test_paces(self):
        from paced import PERIOD, circle_settings

        self.assertEqual(circle_settings(), (50, PERIOD))
        self.assertEqual(circle_settings(True), (55, 50.0))
        for period in (40, 35, 22, 20, 10):
            self.assertEqual(circle_settings(period55=period), (55, period))
        for period in (0, 9, 11, 19, 21, 23, 25, float("nan"), 50):
            with self.assertRaises(ValueError):
                circle_settings(period55=period)
        with self.assertRaises(ValueError):
            circle_settings(True, 40)
