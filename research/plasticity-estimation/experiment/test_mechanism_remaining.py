"""Offline validation of the separate recording after the ring-7 interruption."""

import unittest
from unittest.mock import patch
import numpy as np
from experiment.mechanism_study import BASE, schedule
from experiment.mechanism_remaining import remaining, collect
from experiment.test_mechanism_study import Rig


class TestRemaining(unittest.TestCase):
    def test_design(self):
        original = schedule()
        phases = remaining()
        self.assertEqual(phases[0][0], "baseline")
        self.assertEqual(phases[1][0], "test1_m0_rise")
        self.assertEqual(sum(n.endswith("_rise") for n, _, _ in phases), 20)
        self.assertEqual(sum(n.endswith("_reload") for n, _, _ in phases), 4)
        self.assertEqual(sum(d for _, d, _ in phases), 634.0)
        for a, b in zip(phases[1:], original[65:], strict=True):
            self.assertEqual(a[:2], b[:2])
            np.testing.assert_array_equal(a[2], b[2])

    def test_handoff(self):
        r = Rig()
        r.force[:] = 0.05
        with patch("time.monotonic", side_effect=lambda: r.now):
            collect(r)
        self.assertEqual(r.events[-1]["kind"], "complete")
        self.assertEqual(r.phases, {n for n, _, _ in remaining()})
        np.testing.assert_allclose(r.force, BASE)
        self.assertLess(r.now, 685)
        print("Synthetic elapsed", r.now)
