"""Synthetic clock, six loads and the current ring-7 marker layout only."""

from unittest.mock import patch
from collections import Counter
from itertools import product
import unittest
import numpy as np
from experiment.mechanism_study import schedule, collect, StudyGuard, BASE
from experiment.test_guarded_cycles import Fake


class Rig(Fake):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.limit = 0.75
        self.phases = set()

    def log(self, e):
        if e["kind"] == "arm_poses":
            b = e["bodies"]
            b.pop(2)
            b[1]["name"] = "arm_L2"
            b[1]["position_m"][2] = -0.126
            b[2]["position_m"][0] += 0.012
        if e["kind"] == "sample":
            self.phases.add(e["sequence_phase"])
            if not all(
                k in e
                for k in [
                    "load",
                    "command",
                    "nominal",
                    "motor_status",
                    "frame_age",
                    "scale",
                    "return_only",
                    "received_monotonic_s",
                ]
            ):
                raise AssertionError("Missing data")
        super().log(e)

    def execute(self):
        with patch("time.monotonic", side_effect=lambda: self.now):
            collect(self)


class TestMechanisms(unittest.TestCase):
    def test_design(self):
        steps = schedule()
        self.assertEqual(len(set(x[0] for x in steps)), 162)
        self.assertEqual(sum(d for _, d, _ in steps), 1096.0)
        for block in (1, 2):
            cells = []
            for i, (name, d, u) in enumerate(steps):
                if name.startswith(f"b{block}_") and name.endswith("_rise"):
                    cells.append(
                        (
                            int(u.argmax()),
                            max(u),
                            round((max(u) - 0.1) / d, 3),
                            steps[i + 1][1],
                        )
                    )
            self.assertEqual(
                Counter(cells),
                Counter(product([0, 5], [0.3, 0.45], [0.05, 0.1], [2, 12])),
            )
        self.assertEqual(sum(n.endswith("_reload") for n, _, _ in steps), 4)
        self.assertEqual(sum(d == 90 for _, d, _ in steps), 2)

    def test_full(self):
        r = Rig()
        r.execute()
        self.assertEqual(r.events[-1]["kind"], "complete")
        self.assertEqual(r.phases, set(name for name, _, _ in schedule()))
        u = np.stack([x for _, x in r.commands])
        self.assertLessEqual(u.max(), 0.450001)
        self.assertTrue(((u > 0.100001).sum(1) <= 1).all())
        np.testing.assert_allclose(u[-1], BASE)
        self.assertLess(r.now, 1160)
        print("Synthetic elapsed, samples and phases", r.now, len(u), len(r.phases))

    def test_stop(self):
        r = Rig(blackout=0.31, fault_at=56)
        with self.assertRaisesRegex(RuntimeError, "Tracking timeout"):
            r.execute()
        self.assertLess(r.now, 57)

    def test_layout_and_envelope(self):
        for name in ["arm_L1", "arm_L3"]:
            with self.assertRaisesRegex(RuntimeError, "Unexpected"):
                StudyGuard().update({"bodies": [{"name": name}]}, 0.1)
        with self.assertRaisesRegex(RuntimeError, "envelope"):
            StudyGuard().constrain(0, BASE, BASE + 0.05)


class TestRecovery(unittest.TestCase):
    def test_preload_only(self):
        from experiment.recover_l2 import recover

        r = Rig()
        r.force[0] = 0.345
        with patch("time.monotonic", side_effect=lambda: r.now):
            recover(r)
        u = np.stack([x for _, x in r.commands])
        self.assertTrue(np.all(np.diff(u[:, 0]) <= 1e-8))
        np.testing.assert_allclose(u[-1], BASE)
        self.assertEqual(r.events[-1]["kind"], "complete")

    def test_no_pulls(self):
        from experiment.history_transfer import record

        with self.assertRaisesRegex(RuntimeError, "Only preload"):
            record(Rig(), schedule(), True, cycles=StudyGuard())
