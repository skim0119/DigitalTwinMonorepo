"""Deterministic tests of the real trial and guard with synthetic sensors, no GPIO."""

import unittest
from unittest.mock import patch
import numpy as np
from experiment.guarded_cycles import CycleGuard, schedule, BASE, BODIES, record


class Fake:
    def __init__(self, blackout=0, fault_at=59):
        self.limit = 3.0
        self.blackout = blackout
        self.fault_at = fault_at
        self.now = 0.0
        self.controller = self
        self.last_command = self.pose = self.stamp = None
        self.commands = []
        self.events = []
        self.force = BASE.copy()

    def log(self, e):
        if e["kind"] != "arm_poses":
            self.events.append(e)

    def spin(self, dt):
        self.now = round(self.now + min(dt, 0.02), 5)
        if self.fault_at <= self.now < self.fault_at + self.blackout:
            return
        self.pose = True
        self.stamp = int(self.now * 1e9)
        self.log(
            dict(
                kind="arm_poses",
                stamp=self.stamp,
                bodies=[
                    dict(
                        name=name,
                        position_m=[self.now * 1e-8, 0, z],
                        quaternion_xyzw=[0, 0, 0, 1],
                    )
                    for name, z in zip(BODIES, [0.0, -0.057, -0.176, -0.259])
                ],
            )
        )

    def ready(self):
        return True

    def pid_status(self):
        return self.status()

    def status(self):
        return [(x, 0, 0.0) for x in self.force]

    def refresh_command(self):
        self.force = self.targets.copy()
        self.last_command = self.now
        self.commands.append((self.now, self.force))

    def execute(self):
        with patch("time.monotonic", side_effect=lambda: self.now):
            record(self, schedule(), False, cycles=CycleGuard())


class CyclesTest(unittest.TestCase):
    def test_schedule(self):
        steps = schedule()
        self.assertEqual(sum(d for _, d, _ in steps), 320)
        np.testing.assert_array_equal(
            (np.stack([p for _, _, p in steps]) == 2.5).sum(0), [3] * 6
        )

    def test_nominal(self):
        rig = Fake()
        rig.execute()
        self.assertEqual(rig.events[-1]["kind"], "complete")
        a = np.stack([p for _, p in rig.commands])
        np.testing.assert_allclose(a.max(0), 2.5, atol=0.015)
        np.testing.assert_allclose(a[-1], BASE)
        self.assertLessEqual(np.abs(np.diff(a, axis=0)).max(), 0.010001)

    def test_dropout_under_load(self):
        rig = Fake(0.26)
        with self.assertRaisesRegex(RuntimeError, "Tracking timeout"):
            rig.execute()
        held = [max(p) for t, p in rig.commands if t >= 59]
        self.assertGreater(held[0], 2)
        self.assertTrue(np.all(np.diff(held) <= 0))
        self.assertLess(rig.last_command, 59.235)
        self.assertEqual(rig.events[-1]["kind"], "last_measured_before_stop")

    def test_warning_latches_return(self):
        rig = Fake(0.20)
        with self.assertRaisesRegex(RuntimeError, "returned to verified preload"):
            rig.execute()
        self.assertTrue(
            np.all(np.diff([max(p) for t, p in rig.commands if t >= 59]) <= 0)
        )
        np.testing.assert_allclose(rig.force, BASE)

    def test_preflight_rejects_gap(self):
        rig = Fake(0.2557, 10)
        with self.assertRaises(RuntimeError):
            rig.execute()
        self.assertFalse(rig.commands)

    def test_wrong_limit(self):
        rig = Fake()
        rig.limit = 3.1
        with self.assertRaises(RuntimeError):
            rig.execute()
        self.assertFalse(rig.commands)

    def test_no_overlap(self):
        g = CycleGuard()
        g.qualified = True
        g.n = 1
        g.fresh = 1.0
        a, b = BASE.copy(), BASE.copy()
        a[3], b[4] = 0.16, 0.14
        np.testing.assert_allclose(g.constrain(1.01, a, b), BASE)

    def test_frozen_frame(self):
        g = CycleGuard()
        g.qualified = True
        g.fresh = 1.0
        g.n = 1
        rising = BASE.copy()
        rising[0] = 0.3
        np.testing.assert_allclose(g.constrain(1.01, BASE, rising), rising)
        np.testing.assert_allclose(g.constrain(1.02, BASE, rising), BASE)

    def test_bad_marker(self):
        with self.assertRaisesRegex(RuntimeError, "marker"):
            CycleGuard().update(dict(bodies=[], stamp=1), 1.0)

    def test_publisher_gap(self):
        guard = CycleGuard()
        guard.previous = (10, 10000000000)
        guard.fresh = 10.0
        guard.qualified = True
        with self.assertRaisesRegex(RuntimeError, "Tracking timeout"):
            guard.timing(10.01, 10255700000)
