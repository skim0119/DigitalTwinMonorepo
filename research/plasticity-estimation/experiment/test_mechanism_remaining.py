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


class InterruptedRig(Rig):
    def refresh_command(self):
        if self.targets[0] is None:
            self.last_command = self.now
            self.commands.append((self.now, None))
        else:
            super().refresh_command()


class TestInterruption(unittest.TestCase):
    def test_gaps(self):
        r = InterruptedRig(blackout=0.26, fault_at=56)
        with patch("time.monotonic", side_effect=lambda: r.now):
            collect(r)
        self.assertEqual(r.events[-1]["kind"], "complete")
        disabled = [t for t, u in r.commands if u is None]
        self.assertTrue(56.1 <= min(disabled) < 56.215)
        self.assertGreaterEqual(max(disabled), 56.30)
        self.assertTrue(all(u is None for t, u in r.commands if 56.2 < t < 56.3))
        self.assertTrue(any(e.get("targets_cleared") for e in r.events))
        before = [u for t, u in r.commands if t < min(disabled)][-1]
        after = [u for t, u in r.commands if t > max(disabled)][0]
        self.assertLessEqual(np.max(abs(after - before)), 0.0021)
        np.testing.assert_allclose(r.force, BASE)

    def test_fail_closed(self):
        r = InterruptedRig(blackout=0.5, fault_at=56)
        with (
            patch("time.monotonic", side_effect=lambda: r.now),
            self.assertRaisesRegex(RuntimeError, "Tracking timeout"),
        ):
            collect(r)
        self.assertIsNone(r.commands[-1][1])
        self.assertLess(r.now, 56.38)

    def test_qualification(self):
        r = InterruptedRig(blackout=0.26, fault_at=20)
        r.spin_base = r.spin

        def spin(dt):
            r.spin_base(dt)
            if r.now > 44:
                raise RuntimeError("Reached baseline")

        r.spin = spin
        with (
            patch("time.monotonic", side_effect=lambda: r.now),
            self.assertRaisesRegex(RuntimeError, "Reached baseline"),
        ):
            collect(r)
        self.assertTrue(r.commands)
        self.assertTrue(all(t >= 42 for t, u in r.commands))

    def test_no_activation_on_loss(self):
        r = InterruptedRig(blackout=0.40, fault_at=20)
        with (
            patch("time.monotonic", side_effect=lambda: r.now),
            self.assertRaisesRegex(RuntimeError, "Tracking timeout"),
        ):
            collect(r)
        self.assertFalse(r.commands)
