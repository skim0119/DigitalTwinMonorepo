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
