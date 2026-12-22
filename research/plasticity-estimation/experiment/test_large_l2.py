import unittest
from unittest.mock import patch

import numpy as np

from experiment.large_l2 import LargeGuard, collect, main
from experiment.test_mechanism_study import Rig


class TestLarge(unittest.TestCase):
    def test_cycle(self):
        rig = Rig()
        rig.limit = LargeGuard.cutoff
        with patch("time.monotonic", side_effect=lambda: rig.now):
            collect(rig)
        u = np.stack([v for _, v in rig.commands])
        np.testing.assert_allclose(u.max(0), [0.1, 2.5, 0.1, 0.1, 0.1, 0.1])
        np.testing.assert_allclose(u[-1], 0.1)
        self.assertEqual(rig.events[-1]["kind"], "complete")

    def test_edges(self):
        guard = LargeGuard()
        a = np.array([[0.0, 0, z, 0, 0, 0, 1] for z in [0, -0.126, -0.26]])
        guard.geometry(a)
        guard.qualified = True
        a[2, 2] = -0.21
        guard.geometry(a)
        self.assertTrue(guard.return_only)
        a[2, 2] = -0.26
        guard.geometry(a)
        self.assertTrue(guard.return_only)
        a[2, 2] = -0.20
        with self.assertRaisesRegex(RuntimeError, "distal short"):
            guard.geometry(a)

    def test_reject_flip(self):
        guard = LargeGuard()
        a = np.array([[0.0, 0, z, 0, 0, 0, 1] for z in [0, -0.126, -0.26]])
        guard.geometry(a)
        guard.qualified = True
        a[2, 3:] = [1, 0, 0, 0]
        with self.assertRaisesRegex(RuntimeError, "rotation"):
            guard.geometry(a)

    def test_missing_verification(self):
        with patch("sys.argv", ["large_l2", "collect"]), self.assertRaises(SystemExit):
            main()

    def test_force_warning_unloads_without_resuming(self):
        class Overshoot(Rig):
            def refresh_command(self):
                super().refresh_command()
                if self.force[1] >= 2.5 and not getattr(self, "triggered", False):
                    self.force = self.force.copy()
                    self.force[1] = 2.61
                    self.triggered = True

        rig = Overshoot()
        rig.limit = LargeGuard.cutoff
        with patch("time.monotonic", side_effect=lambda: rig.now):
            with self.assertRaisesRegex(RuntimeError, "returned to verified preload"):
                collect(rig)
        u = np.array([v[1] for _, v in rig.commands])
        self.assertTrue(rig.triggered)
        self.assertTrue((np.diff(u[u.argmax() :]) <= 0).all())
        self.assertAlmostEqual(u[-1], 0.1)

    def test_curved_start(self):
        guard = LargeGuard()
        a = np.array(
            [
                [0.0, 0, 0, 0, 0, 0, 1],
                [-0.014, 0, -0.125, 0, 0, 0, 1],
                [-0.046, -0.037, -0.24, 0, 0, 0, 1],
            ]
        )
        guard.geometry(a)
        self.assertEqual(guard.factor, 1)
        a[2, 0] -= 0.006
        with self.assertRaises(RuntimeError):
            guard.geometry(a)

    def test_five_repeats(self):
        rig = Rig()
        rig.limit = LargeGuard.cutoff
        with patch("time.monotonic", side_effect=lambda: rig.now):
            collect(rig, 5)
        u = np.stack([v for _, v in rig.commands])
        self.assertEqual(np.count_nonzero(np.diff((u[:, 1] > 2.4).astype(int)) == 1), 5)
        np.testing.assert_allclose(u[-1], 0.1)
        self.assertEqual(rig.events[-1]["kind"], "complete")

    def test_crossing_straight_and_absolute_limit(self):
        guard = LargeGuard()
        a = np.array(
            [
                [0.0, 0, 0, 0, 0, 0, 1],
                [-0.012, 0, -0.125, 0, 0, 0, 1],
                [-0.070, 0, -0.233, 0, 0, 0, 1],
            ]
        )
        guard.geometry(a)
        guard.qualified = True
        a[1, :3] = [0.040, 0, -0.119]
        a[2, :3] = [0.137, 0, -0.161]
        guard.geometry(a)
        self.assertFalse(guard.return_only)
        a[1, :3] = [0.050, 0, -0.116]
        a[2, :3] = [0.160, 0, -0.090]
        with self.assertRaisesRegex(RuntimeError, "straight reference"):
            guard.geometry(a)

    def test_all_motors(self):
        from experiment.large_l2 import ALL

        rig = Rig()
        rig.limit = LargeGuard.cutoff
        with patch("time.monotonic", side_effect=lambda: rig.now):
            collect(rig, motors=ALL)
        u = np.stack([v for _, v in rig.commands])
        np.testing.assert_allclose(u.max(0), 2.5)
        self.assertTrue(((u > 0.100001).sum(1) <= 1).all())
        np.testing.assert_allclose(u[-1], 0.1)
        self.assertEqual(rig.events[-1]["kind"], "complete")
        self.assertEqual(sum(e["kind"] == "preload_reference" for e in rig.events), 1)
        self.assertEqual(len([ph for ph in rig.phases if ph.endswith("_recover")]), 6)

    def test_retained_bend(self):
        from experiment.large_l2 import ALL

        guard = LargeGuard()
        guard.motors = ALL
        a = np.array(
            [
                [0.0, 0, 0, 0, 0, 0, 1],
                [-0.007, 0.012, -0.125, 0, 0, 0, 1],
                [0.043, 0.074, -0.2, 0, 0, 0, 1],
            ]
        )
        guard.geometry(a)
        self.assertFalse(guard.return_only)
        a[2, :3] = a[1, :3]
        with self.assertRaises(RuntimeError):
            guard.geometry(a)
