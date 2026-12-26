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

    def test_custom_is_offline_and_cannot_authorize_motion(self):
        p = self.planner
        p.args.live = True
        p.job = dict(session="old", geometry={})
        p.checked = True
        values = dict(
            center=[37, -55, -137],
            yaw=-151.5,
            elevation=31.3,
            roll=0,
            radius=20,
            length=180,
            pair=29.5,
            tip=8,
        )
        scene = p.dispatch("/custom", dict(values=values))
        self.assertFalse(scene["live"])
        self.assertIsNone(p.job)
        self.assertFalse(p.checked)
        args = dict(revision=scene["revision"], goals=[], speed=1, rounds=1)
        result = p.dispatch("/plan", args)
        json.dumps([scene, result], allow_nan=False)
        self.assertTrue(result["trials"])
        self.assertNotIn("session", result)
        for path in ("/run", "/check", "/clips"):
            with self.assertRaisesRegex(ValueError, "simulation only"):
                p.dispatch(path, dict(args, session="old", confirm=True))
        self.assertEqual(self.ui.mock_calls, [])
        changed = p.dispatch(
            "/custom",
            dict(
                values=dict(
                    values,
                    center=[0, 0, -150],
                    radius=30,
                    length=200,
                    yaw=0,
                    elevation=90,
                    pair=20,
                )
            ),
        )
        np.testing.assert_allclose(changed["geom"]["axis"], [0, 0, 1], atol=1e-12)
        np.testing.assert_allclose(
            changed["markers"], [[0, 0, -42], [0, 37, -230], [0, -37, -230]], atol=1e-10
        )
        self.assertEqual(rig.radius(p.cfg["cylinder"]), 30)
        self.assertEqual(
            planner_web.r20.exclusions(p.cfg), ((55, -np.inf, -60), (30, 90, 118))
        )
        rig.check_goal(p.cfg, [1, 89, 90])
        with self.assertRaisesRegex(ValueError, "exclusion"):
            rig.check_goal(p.cfg, [1, -60, 90])
        with self.assertRaisesRegex(ValueError, "changed"):
            p.dispatch("/plan", args)
        for field, bad in (
            ("radius", -5),
            ("length", 40),
            ("pair", 160),
            ("elevation", -90),
            ("roll", float("nan")),
        ):
            with self.assertRaises(ValueError):
                p.dispatch("/custom", dict(values=dict(values, **{field: bad})))
        live = p.dispatch("/refresh", {})
        self.assertTrue(live["live"])
        self.assertFalse(p.custom)
        self.ui.snapshot.assert_called_once()
        self.ui.collect.assert_not_called()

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
