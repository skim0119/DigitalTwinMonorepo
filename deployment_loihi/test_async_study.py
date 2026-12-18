import unittest
import numpy as np
from async_study import simulate, CENTERS


class AsyncTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref, _ = simulate(6, "off")

    def playback(self, dt, mode="async"):
        return simulate(
            6, mode, CENTERS["distal"], np.broadcast_to(dt, (120,)), ref=self.ref
        )

    def test_zero_delay(self):
        a, s = self.playback(0)
        b, _ = self.playback(0, "local")
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(s, [120, 0, 0, 0, 0])
        self.assertGreater(a[:, 6].max(), 0)
        self.assertGreater(abs(a[:, 10]).max(), 0.1)

    def test_fresh_boundary_and_stall(self):
        a, s = self.playback(100)
        self.assertEqual(s[0], 118)
        self.assertEqual(a[9, 11], -1)
        self.assertEqual(a[10, 11], 100)
        b, s = self.playback(101)
        self.assertEqual(s[0], 0)
        self.assertEqual(s[1] + s[2], 120)
        self.assertTrue((b[:, 10] == 0).all())
        self.assertEqual(b[-1, 12], 24)

    def test_burst_order_and_causality(self):
        delays = np.zeros(120)
        delays[55:60] = 171
        a, s = self.playback(delays)
        b, _ = self.playback(0)
        np.testing.assert_array_equal(a[:275], b[:275])
        source = 10 * np.arange(len(a)) - a[:, 11]
        self.assertTrue((np.diff(source) >= 0).all())
        self.assertTrue((np.diff(a[:, 12]) <= 2).all())
        self.assertTrue((np.abs(np.diff(a[:, 10])) <= 0.600001).all())
        self.assertEqual(sum(s[:3]), 120)
        self.assertGreater(s[1], 0)

    def test_clear(self):
        a, _ = simulate(6, "async", None, np.full(120, 70.0), ref=self.ref)
        np.testing.assert_array_equal(a[:, :11], self.ref[:, :11])

    def test_invalid(self):
        for delay in (-1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                self.playback(delay)
