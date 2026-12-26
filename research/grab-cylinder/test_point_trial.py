"""Offline tests for the one-ball browser workflow. No hardware or cameras."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import planner_web
import point_trial
import point_replay
import rig
import xrkinescope


class PointTrialTest(TestCase):
    def test_tension_and_release(self):
        cfg = dict(total_target_kgf=3, slew_kgf_s=0.5, speed=1)
        for speed in (1, 0.5, 0.25):
            cfg["speed"] = speed
            table, row = point_trial.tension(cfg, [-120, -70, -109])
            self.assertLessEqual(np.max(table.sum(1)), 3 + 1e-9)
            self.assertLessEqual(
                np.max(np.abs(np.diff(table, axis=0))) * rig.RATE, 0.5 * speed
            )
            self.assertLessEqual(table.max(), 2.5 + 1e-9)
            np.testing.assert_allclose(table[-rig.RATE :], rig.PRELOAD)
            self.assertEqual(row["release"] - row["hold"], rig.RATE)

    def test_independent_simulator_and_experiment(self):
        self.p.preview.simulation = {"plan_id": "simulated"}
        self.p.checked = True
        with self.assertRaisesRegex(ValueError, "Simulation only"):
            self.p.dispatch("/simulation/run", self.req)
        self.p.dispatch("/disarm", {"revision": "other-browser"})
        self.assertTrue(self.p.checked)
        self.p.dispatch("/disarm", self.req)
        self.assertFalse(self.p.checked)
        self.assertIsNone(self.p.job)
        self.assertEqual(self.p.preview.simulation["plan_id"], "simulated")
        self.ui.collect.assert_not_called()

    def test_guide_has_correct_ball_offset_and_never_changes_measured_pose(self):
        cfg = dict(rig.profile(), length_mm=180, r20_tip_offset_mm=8)
        s = dict(bodies=dict(arm_base=[0, 0, 0, 0, 0, 0, 1]))
        geom = dict(center_mm=[0, 0, -145], axis=[0, 1, 0])
        guide = point_trial.placement(cfg, s, geom)
        self.assertEqual(geom["center_mm"], [0, 0, -145])
        for key in ("target", "measured"):
            self.assertAlmostEqual(np.linalg.norm(np.diff(guide[key], axis=0)), 98)

    def test_no_replay_extrapolation_or_interpolation_across_dropouts(self):
        m = point_replay.interpolate(
            np.arange(-1, 8), np.array([0, 2, 6]), np.array([[0], [4], [6]]), 3
        )
        np.testing.assert_allclose(
            m.ravel(), [np.nan, 0, 2, 4, np.nan, np.nan, np.nan, 6, np.nan]
        )

    def setUp(self):
        self.ui = Mock()
        args = SimpleNamespace(
            live=True, point_tip=True, workers=1, video_dir=None, mac_cameras=False
        )
        self.p = planner_web.Planner(args, self.ui)
        self.p.snap = {"setup": True}
        self.p.revision = "rev"
        self.p.job = dict(session="current", geometry={}, config={"cameras": []})
        self.p.history = Mock(return_value=[])
        self.req = dict(session="current", revision="rev", cameras=[], confirm=True)

    @patch("xrkinescope.request")
    def test_video_off_runs_without_service_and_plan_is_consumed(self, api):
        with xrkinescope.record({"xrkinescope": []}):
            self.p.dispatch("/video", {"enabled": False})
            self.ui.collect.return_value = dict(status="checked", needs_trim=True)
            self.assertTrue(self.p.dispatch("/check", self.req)["needs_trim"])
            self.ui.collect.return_value = dict(status="complete")
            self.p.dispatch("/run", self.req)
            self.assertEqual(self.ui.collect.call_args.args[1]["xrkinescope"], [])
            self.assertFalse(self.ui.collect.call_args.args[3])
            with self.assertRaises(ValueError):
                self.p.dispatch("/run", self.req)
        api.assert_not_called()

    @patch("xrkinescope.available", return_value=["cam"])
    def test_video_change_cancels_readiness(self, discover):
        self.p.checked = True
        self.p.dispatch("/video", {"enabled": True})
        with self.assertRaisesRegex(ValueError, "Video setting"):
            self.p.dispatch("/run", self.req)
        with self.assertRaisesRegex(ValueError, "Check the equipment"):
            self.p.dispatch("/run", dict(self.req, cameras=["cam"]))
        self.ui.collect.assert_not_called()

    @patch("xrkinescope.request")
    def test_start_confirm_and_stop_only_our_own_take_on_error(self, api):
        api.side_effect = [
            dict(cameras=[dict(id="usb", recording=False)]),
            dict(changed=True, serverDate=124),
            dict(cameras=[dict(id="usb", recording=True, takeId="a")]),
            dict(takeId="a"),
            dict(changed=True),
        ]
        job = dict(xrkinescope=["usb"])
        with self.assertRaisesRegex(RuntimeError, "controller"):
            with xrkinescope.record(job):
                self.assertEqual(job["xr_takes"]["usb"]["takeId"], "a")
                raise RuntimeError("controller")
        api.assert_called_with("stop", "usb")

    @patch("point_replay.replay")
    def test_review_disarms_prior_job_even_if_archive_unreadable(self, read):
        self.p.checked = True
        read.side_effect = ValueError("bad archive")
        with self.assertRaisesRegex(ValueError, "bad archive"):
            self.p.dispatch("/recording", dict(id="../../untrusted"))
        self.assertIsNone(self.p.job)
        self.assertFalse(self.p.checked)
        self.ui.collect.assert_not_called()
