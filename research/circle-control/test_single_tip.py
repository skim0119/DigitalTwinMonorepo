import unittest
import numpy as np
from single_tip import select


class TestSingleTip(unittest.TestCase):
    def test_gate(self):
        base = np.array([200, 300, 1274])
        tip = np.array([0, 37, -275])
        points = base + np.array([tip, tip, [0, 0, -120], [1000, 100, -550]])
        np.testing.assert_allclose(select(points, base), tip)
        self.assertIsNone(select([], base))
        self.assertIsNone(select(points[2:], base))
        self.assertIsNone(select(points, base, tip + 20))
        self.assertIsNone(select(np.vstack([points, base + tip + 12]), base))

    def test_slip(self):
        from single_tip import SlipGate

        gate = SlipGate()
        start = np.zeros(3)
        previous = np.array([-1.0, 0, 0])

        def check(x, t):
            return gate.confirm(
                previous, start, 0, np.array([x, 0.0, 0.0]), t * 1000000
            )

        for x, t in [(-9, 20), (25, 40), (10, 140)]:
            self.assertFalse(check(x, t))
        self.assertFalse(check(8, 20))
        self.assertFalse(check(16, 24))
        self.assertEqual(
            [check(8 + i, 32 + 5 * i) for i in range(5)], [False] * 4 + [True]
        )
        self.assertFalse(check(9, 55))
        self.assertFalse(check(9, 55))
        self.assertEqual(gate.pending, [])

    def test_continuous_slip(self):
        from single_tip import SlipGate

        def follow(samples):
            gate = SlipGate()
            return [
                gate.confirm(
                    np.array([-1.0, 0, 0]),
                    np.zeros(3),
                    0,
                    np.array([x, 0.0, 0.0]),
                    t * 1000000,
                )
                for t, x in samples
            ]

        self.assertEqual(
            follow([(40, 10), (50, 13), (100, 16), (130, 32), (145, 39)]),
            [False] * 4 + [True],
        )
        for bad in [
            [(40, 10), (45, 11), (50, 12), (55, 13), (60, 35)],
            [(40, 10), (45, 11), (50, 12), (55, 13), (60, 8)],
            [(40, 10), (45, 11), (50, 12), (55, 13), (180, 17)],
            [(40 + i * 5, 10) for i in range(8)],
        ]:
            self.assertFalse(any(follow(bad)))

    def test_heading_gap(self):
        from collections import deque
        from single_tip import retain_heading

        history = deque()
        for ms in (0, 5, 10, 57):
            retain_heading(history, ms * 1000000, None)
        self.assertEqual([t for t, _ in history], [10000000, 57000000])
        retain_heading(history, 130000000, None)
        self.assertEqual(len(history), 1)
