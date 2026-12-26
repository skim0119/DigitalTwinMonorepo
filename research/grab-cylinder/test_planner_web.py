"""Exercise the browser contract offline. No network connections or drives."""

from types import SimpleNamespace
import json
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import planner_web
import rig
from rig_plan import fixture


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.cfg, snap = fixture()
        snap["updating"] = list(snap["bodies"])
        self.ui = Mock()
        self.ui.load.return_value = self.cfg
        self.ui.snapshot.return_value = snap
        args = SimpleNamespace(
            live=False, profile="test", workers=4, mac_cameras=False, video_dir=None
        )
        self.planner = planner_web.Planner(args, self.ui)

    @patch(
        "cylinder_r20.read_spirob",
        return_value=[[10, -105, -2], [-26, 50, 18], [16, 55, -16]],
    )
    def test_nominal_r20(self, read_spirob):
        self.ui.load.side_effect = lambda *_: rig.profile()
        self.ui.snapshot.return_value = dict(
            updating=["arm_base", "arm_cyl_r20"],
            bodies=dict(
                arm_base=[
                    -0.05896,
                    -0.11581,
                    1.29126,
                    0.01342,
                    0.00129,
                    0.01121,
                    0.999846,
                ],
                arm_cyl_r20=[
                    -0.04115,
                    -0.04157,
                    1.1082,
                    0.108315,
                    -0.32765,
                    0.26691,
                    0.899818,
                ],
            ),
        )
        snapshot = self.planner.refresh()
        self.assertTrue(snapshot["assumed"])
        self.assertIn("arm_tip", snapshot["missing"])
        data = dict(revision=snapshot["revision"], speed=1, rounds=1, goals=[])
        result = self.planner.dispatch("/plan", data)
        json.dumps(result, allow_nan=False)
        self.assertEqual(len(result["trials"]), 8)
        contacts = {
            (t["prediction"]["winding"], t["prediction"]["side"])
            for t in result["trials"]
        }
        self.assertTrue({(-1, "Far"), (1, "Near")} <= contacts)
        self.assertTrue(
            any(t["prediction"]["angle_deg"] > 90 for t in result["trials"])
        )
        for trial in result["trials"]:
            self.assertGreater(trial["prediction"]["turn"], 0)
            self.assertEqual(set(trial["prediction"]["friction_check"]), {"-1%", "+1%"})
            self.assertTrue(trial["prediction"]["rest"]["ready"])
            self.assertEqual(trial["stop"], trial["knots_60hz"][-1])
            self.assertEqual(np.shape(trial["frames"])[1:], (20, 3))
        self.assertIsNone(self.planner.job)
        with patch("preview.discover", return_value=[]) as discover:
            self.planner.dispatch("/plan", dict(data, goals=[[-1, 0, 180]]))
            self.assertEqual(discover.call_args.args[2], [-1, 0, 180])
            with self.assertRaisesRegex(ValueError, "180"):
                self.planner.dispatch("/plan", dict(data, goals=[[-1, 0, 181]]))
        with self.assertRaises(ValueError):
            self.planner.dispatch("/run", data)
        self.ui.collect.assert_not_called()
        self.planner.refresh()
        self.assertEqual(read_spirob.call_count, 2)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.planner.dispatch("/plan", data)

    def test_check_required_and_single_use(self):
        p = self.planner
        p.args.live = True
        p.refresh()
        p.job = dict(session="example", geometry={})
        data = dict(revision=p.revision, session="example", confirm=True)
        with self.assertRaisesRegex(ValueError, "Check the equipment"):
            p.dispatch("/run", data)
        self.ui.collect.return_value = dict(status="checked")
        p.dispatch("/check", data)
        self.assertNotEqual(self.ui.collect.call_args.args[1]["session"], "example")
        self.ui.collect.return_value = dict(status="complete")
        p.dispatch("/run", data)
        with self.assertRaises(ValueError):
            p.dispatch("/run", data)
        self.assertEqual(self.ui.collect.call_count, 2)

    def test_loss_of_browser_and_stop_latch(self):
        p = self.planner
        p.phase = "hold"
        p.running = "trial"
        p.last = time.monotonic()
        data = dict(session=p.running)
        p.dispatch("/release", data)
        self.assertEqual(p.heartbeat("hold", 0.3), b"r")
        p.dispatch("/stop", data)
        p.dispatch("/release", data)
        self.assertEqual(p.heartbeat("hold", 0.3), b"x")
        p.command = b"."
        p.last -= 3
        self.assertEqual(p.heartbeat("hold", 0.3), b"x")
