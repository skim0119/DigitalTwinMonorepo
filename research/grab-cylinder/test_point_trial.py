"""Offline tests for the one-ball browser workflow. No hardware or cameras."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import collect_rig
from planner_session import PlannerSession
import planner_web
import point_profile
import point_replay
import point_trial
import preview
import rig
import xrkinescope


class PointTrialTest(TestCase):
    def test_recording_sizes(self):

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "mocap.jsonl").write_bytes(b"123")
            (folder / "controls.jsonl").touch()
            (folder / "summary.json").write_bytes(b"{}")
            (folder / "camera").mkdir()
            (folder / "camera" / "frame").write_bytes(b"1234")
            (folder / "link").symlink_to(folder / "camera")
            self.assertEqual(point_replay.recording_sizes(folder),
                             dict(total=9, mocap=3, controls=0))

    def test_profile_edits(self):
        cfg = dict(slew_kgf_s=0.5, speed=1, target_limit_kgf=2.5)
        table, tr = point_trial.tension(cfg, [-98, -40])
        job = dict(config=cfg, trials=[tr], targets=table.tolist())
        profile = point_profile.describe(job)
        values = np.asarray(profile["values"])
        np.testing.assert_allclose(point_profile.rebuild(job, values), table)
        reduced = (values - rig.PRELOAD) * .95 + rig.PRELOAD
        self.assertLess(point_profile.rebuild(job, reduced).max(), table.max())
        for k, value in [(0, .5), (1, np.nan), (1, 3), (profile["release"], .55)]:
            invalid = values.copy()
            invalid[k, 0] = value
            with self.assertRaises(ValueError):
                point_profile.rebuild(job, invalid)

    def test_prepare_preserves_selected_motion_and_slew(self):
        cfg = dict(target_limit_kgf=rig.POINT_TARGET, slew_kgf_s=0.5, speed=0.75)
        table, tr = point_trial.tension(cfg, [-98, -40])
        direct, unchanged = point_trial.prepend_preparation(cfg, table, tr, 90, 0)
        self.assertIs(direct, table)
        self.assertEqual(unchanged["prepare_ticks"], 0)
        full, shifted = point_trial.prepend_preparation(cfg, table, tr, 90, 1.05)
        k = shifted["prepare_ticks"]
        np.testing.assert_array_equal(full[k:], table)
        np.testing.assert_allclose(full[k - rig.RATE // 2:k], rig.PRELOAD)
        self.assertEqual(shifted["knots"][0], k)
        self.assertEqual(shifted["start"], 0)
        for field in ("hold", "release", "stop"):
            self.assertEqual(shifted[field], tr[field] + k)
        self.assertLessEqual(full.max(), rig.POINT_TARGET)
        self.assertGreater(full.sum(axis=1).max(), 3)
        rate = np.abs(np.diff(full, axis=0)).max() * rig.RATE
        self.assertLessEqual(rate, 0.375)

    def test_preview_uses_tip_extension_and_all_frames(self):

        poses = np.zeros((3, 20, 3))
        poses[:, -2, 0] = -preview.LENGTHS[-1]
        poses[1, :, 0] += 0.02
        geom = dict(r20_balls_mm=[[80, 0, 0], [100, 80, 0], [100, -80, 0]])
        report = {}
        cost = preview.marker_cost(report, poses, {}, geom)
        self.assertAlmostEqual(report["marker_spacing_mm"], 48.2)
        self.assertAlmostEqual(cost, rig.spacing_penalty(48.2))
        self.assertEqual(preview.marker_cost({}, poses, {}, {}), 0)

    @patch("rig.validate")
    @patch("point_replay.view")
    @patch("point_trial.Search")
    def test_direct_deploy_checks_only_selected_motion(self, search, view, validate):
        preview = self.p.preview
        preview.snap, preview.revision = self.p.snap, "preview"
        preview.cfg = self.p.cfg = dict(cylinder="arm_cyl_r20", length_mm=180,
            r20_side_z_mm=-60, target_limit_kgf=rig.POINT_TARGET, slew_kgf_s=.5)
        preview.geom = self.p.geom = dict(center_mm=[0, 0, -150], axis=[0, 1, 0],
            markers_mm={"arm_tip": [0, 0, -240]},
            r20_balls_mm=[[0, 0, -140], [10, 0, -150], [20, 0, -150]])
        row = dict(prediction={}, goal=[-1, 5, 90], release=117,
                   knots_60hz=[0, 42, 117, 171, 291],
                   bend_knots_N_deg=[[0, 0], [45, 120], [45, 120], [0, 0], [0, 0]])
        preview.simulation = dict(plan_id="current", speed=1, trials=[{}, row])
        with self.assertRaisesRegex(ValueError, "forward playback"):
            self.p.dispatch("/simulation/refine", dict(revision="preview", plan_id="current", index=1))
        req = dict(self.req, index=1, preview_revision="preview", plan_id="current",
                   speed=1, direct=True)
        poses = np.zeros((4, 20, 3))
        engine = search.return_value
        engine.verify.side_effect = lambda table, tr, *_, **kw: (table, dict(tr, approach=None), poses)
        engine.pid_job.side_effect = lambda table, tr, *_: (
            dict(config=dict(speed=1), geometry=self.p.geom, trials=[tr], targets=table), poses)
        self.p.dispatch("/deploy", req)
        engine.optimize.assert_not_called()
        self.assertEqual(engine.verify.call_count, 3)
        self.assertIsNone(self.p.job["trials"][0]["approach"])
        self.assertTrue(all(c.kwargs["safety_only"] for c in engine.verify.call_args_list[1:]))
        self.assertEqual(engine.check_rate.call_count, 2)
        self.assertEqual(self.p.job["trials"][0]["source"]["index"], 1)
        self.assertFalse(self.p.checked)
        engine.verify.side_effect = ValueError("Marker spacing")
        with self.assertRaisesRegex(ValueError, "Marker spacing"):
            self.p.dispatch("/deploy", req)
        self.assertIsNone(self.p.job)
        self.ui.collect.assert_not_called()

    @patch("planner_session.PHYSICAL_OPTIMIZE", True)
    @patch("rig.validate")
    @patch("point_replay.view")
    @patch("point_trial.snapshot")
    @patch("point_trial.Search")
    def test_deploy_uses_only_current_server_selection(self, search, snapshot, view, validate):
        preview = self.p.preview
        preview.snap = self.p.snap
        preview.revision = "preview"
        preview.cfg = self.p.cfg = dict(cylinder="arm_cyl_r20", length_mm=180)
        preview.geom = self.p.geom = dict(center_mm=[20, 0, -150], axis=[0, 1, 0])
        selected = dict(id=2, prediction={"side":"Far"})
        preview.simulation = dict(plan_id="current", speed=1, trials=[{"id": 1}, selected])
        req = dict(self.req, index=1, preview_revision="preview", plan_id="current", speed=1)
        with self.assertRaisesRegex(ValueError, "Optimize"):
            self.p.dispatch("/deploy", req)
        self.p.geom = dict(preview.geom, markers_mm={"arm_tip": [0, 0, -240]},
                           r20_balls_mm=[[0, 0, -140], [10, 0, -150], [20, 0, -150]])
        snapshot.return_value = self.p.cfg, self.p.snap
        search.return_value.geom = self.p.geom
        job = dict(session="verified", geometry=self.p.geom, config=dict(speed=1),
                   tip_reference_mm=[[0, 0, -240]], targets=[[0.1]*6],
                   trials=[dict(start=0, stop=1)])
        poses = np.zeros((4, 20, 3))
        search.return_value.optimize.return_value = job, poses
        selection = dict(req, revision="preview")
        result = self.p.dispatch("/simulation/refine", selection)
        self.assertEqual(search.return_value.optimize.call_args.args[:3], (selected, "current", 1))
        self.assertIsNone(self.p.job)
        self.ui.save_plan.assert_not_called()
        req["verified"] = result["trial"]["verified"]
        for invalid in (dict(index=0), dict(speed=.75), dict(verified="old")):
            with self.assertRaises(ValueError):
                self.p.dispatch("/deploy", dict(req, **invalid))
        self.p.checked = True
        self.p.dispatch("/deploy", req)
        self.assertEqual(self.p.job["targets"], job["targets"])
        self.assertNotEqual(self.p.job["session"], job["session"])
        self.assertIs(view.call_args.args[1], poses)
        search.return_value.optimize.assert_called_once()
        validate.assert_called_once()
        self.assertFalse(self.p.checked)
        for invalid in (dict(index=-1), dict(plan_id="old"), dict(preview_revision="old")):
            with self.assertRaises(ValueError):
                self.p.dispatch("/deploy", dict(req, **invalid))
            self.assertIsNone(self.p.job)
        preview.custom = True
        with self.assertRaises(ValueError):
            self.p.dispatch("/deploy", req)
        preview.custom = False
        preview.geom = dict(preview.geom, center_mm=[30, 0, -150])
        with self.assertRaisesRegex(ValueError, "moved"):
            self.p.dispatch("/deploy", req)
        preview.geom = self.p.geom
        self.p.geom = dict(self.p.geom, markers_mm={"arm_tip": [0, 0, -230]})
        with self.assertRaisesRegex(ValueError, "Setup changed"):
            self.p.dispatch("/deploy", req)
        self.assertFalse(preview.verified)
        self.assertIsNone(self.p.job)
        self.p.dispatch("/simulation/refine", selection)
        search.return_value.optimize.side_effect = ValueError("No verified motion")
        with self.assertRaisesRegex(ValueError, "No verified motion"):
            self.p.dispatch("/simulation/refine", selection)
        self.assertFalse(preview.verified)
        self.ui.collect.assert_not_called()

    def test_direction_cannot_replace_selected_plan(self):
        with self.assertRaisesRegex(ValueError, "Compare plans"):
            self.p.dispatch("/approach", dict(self.req, side="bottom"))
        self.ui.collect.assert_not_called()

    def test_invalid_approach_never_searches(self):
        with self.assertRaisesRegex(ValueError, "above or below"):
            point_trial.Search.plan(None, "either", 1, Mock())

    def test_adaptation_stretches_only_approach(self):
        cfg = dict(target_limit_kgf=rig.POINT_TARGET, slew_kgf_s=1, speed=1)
        table, tr = point_trial.tension(cfg, [-98, -40])
        table, tr = point_trial.prepend_preparation(cfg, table, tr, 90, 0.45)
        tr["uuid"] = "trial"
        job = dict(session="parent", targets=table.tolist(), trials=[tr])
        k = tr["prepare_ticks"]
        rows = [dict(trial="trial", sample=k+i, target_kgf=[0.6]*6,
                     measured_kgf=[0.4]*6, target_rate_kgf_s=[0.2]*6) for i in range(60)]
        updated, nxt = point_trial.adapt_table(job, rows)
        self.assertGreater(nxt["hold"], tr["hold"])
        self.assertEqual(nxt["adaptation"]["parent_session"], "parent")
        np.testing.assert_array_equal(updated[:k], table[:k])
        np.testing.assert_array_equal(updated[nxt["hold"]:], table[tr["hold"]:])
        self.assertLessEqual(updated.max(), table.max())
        with self.assertRaises(ValueError):
            point_trial.adapt_table(job, rows[:10])
        rows[2]["measured_kgf"][1] = np.nan
        with self.assertRaises(ValueError):
            point_trial.adapt_table(job, rows)

    def test_reject_live_mpc(self):
        with self.assertRaises(ValueError):
            rig.validate(dict(schema="grab-cylinder/tip-mpc-1"))

    def test_retime_preserves_guide_ratios_and_slew_headroom(self):
        cfg = dict(target_limit_kgf=rig.POINT_TARGET, slew_kgf_s=0.5, speed=0.75)
        limit = cfg["target_limit_kgf"]
        for requested, expected in ((0.75 * limit, 0.75 * limit), (1.05 * limit, limit)):
            with self.subTest(requested_kgf=requested):
                peak_n = requested * point_trial.NEWTONS_PER_KGF
                pull = [peak_n / 3, peak_n, 0, 0, 0, 0]
                zero = [0] * 6
                motion = SimpleNamespace(
                    ticks=np.array([0, 20, 95, 105, 225]),
                    release=2,
                    effort=np.array([zero, pull, pull, zero, zero]),
                )
                table, tr = point_trial.retime(cfg, motion)
                peak = table[tr["hold"], point_trial.MAPPING]
                np.testing.assert_allclose(peak, [expected / 3, expected, 0, 0, 0, 0])
                self.assertLessEqual(abs(np.diff(table, axis=0)).max() * rig.RATE, 0.375)
                np.testing.assert_allclose(table[-rig.RATE :], rig.PRELOAD)

    def test_tension_and_release(self):
        cfg = dict(target_limit_kgf=rig.POINT_TARGET, slew_kgf_s=1, speed=1)
        for speed in (1, 0.5, 0.25):
            cfg["speed"] = speed
            table, row = point_trial.tension(cfg, [-120, -70, -109])
            self.assertGreater(np.max(table.sum(1)), 3)
            self.assertEqual(table.min(), 0)
            self.assertLessEqual(
                np.max(np.abs(np.diff(table, axis=0))) * rig.RATE, speed
            )
            self.assertLessEqual(table.max(), rig.POINT_TARGET + 1e-9)
            np.testing.assert_allclose(table[-rig.RATE :], rig.PRELOAD)
            self.assertEqual(row["release"] - row["hold"], rig.RATE)

    def test_active_release_follows_hold_before_ramping_to_preload(self):
        cfg = dict(target_limit_kgf=rig.POINT_TARGET, slew_kgf_s=1, speed=1)
        angles = (-153, -100, -120, -60, 70, 120)
        unwind = (-60, -100, -155, 155, 120)
        table, row = point_trial.tension(cfg, angles, unwind)
        plain, _ = point_trial.tension(cfg, angles)
        j = row["release"]
        np.testing.assert_array_equal(table[: j + 1], plain[: j + 1])
        self.assertEqual(row["knots"][len(angles) + 1], j)
        first_unwind = row["knots"][len(angles) + 2]
        self.assertGreater(np.abs(table[j] - table[first_unwind]).max(), 1)
        self.assertGreater(table.sum(1).max(), 3)
        self.assertLessEqual(abs(np.diff(table, axis=0)).max() * rig.RATE, 1.0)
        np.testing.assert_allclose(table[-rig.RATE :], rig.PRELOAD)

    def test_preview_has_no_experiment_controls(self):
        preview_session = self.p.preview
        self.assertIs(type(preview_session), PlannerSession)
        self.assertIsNot(preview_session.lock, self.p.lock)
        for route in ("run", "deploy", "stop", "release", "check", "disarm", "recording"):
            with self.subTest(route=route), self.assertRaisesRegex(ValueError, "Simulation only"):
                self.p.dispatch("/simulation/" + route, self.req)
        self.ui.collect.assert_not_called()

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

    @patch("point_trial.Search")
    @patch("rig.geometry")
    @patch("point_trial.snapshot")
    def test_refresh_uses_only_measured_cylinder(self, snapshot, geometry, search):
        snapshot.return_value = ({}, {"bodies": {}})
        geometry.return_value = {"center_mm": [11, 21, -170], "axis": [1, 0, 0]}
        self.p.describe = Mock(return_value={"geom": geometry.return_value})
        scene = self.p.refresh()
        self.assertEqual(scene["geom"], geometry.return_value)
        self.assertNotIn("guide", scene)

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
            live=True, profile=None, workers=1, video_dir=None, mac_cameras=False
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

    @patch("xrkinescope.available", return_value=["left", "right"])
    def test_tip_switch_preserves_profile_and_video(self, cameras):
        job = self.p.job
        job["targets"] = [[.1] * 6]
        self.p.dispatch("/video", {"enabled": True})
        snap = dict(bodies={}, tip_source="rigid", updating=["arm_tip", "arm_L1"])
        with patch("point_trial.snapshot", return_value=({}, snap)), patch("rig.geometry"):
            info = self.p.dispatch("/tip-source", dict(tip_source="rigid"))
        self.assertEqual(info["tracked"], snap["updating"])
        self.assertIs(self.p.job, job)
        req = dict(self.req, tip_source="auto", cameras=cameras.return_value)
        self.ui.collect.side_effect = [dict(status="checked", tip_source="rigid"),
                                       dict(status="complete")]
        self.p.dispatch("/check", req)
        with self.assertRaisesRegex(ValueError, "Tip source changed"):
            self.p.dispatch("/run", dict(req, tip_source="single"))
        self.p.dispatch("/run", req)
        executed = self.ui.collect.call_args.args[1]
        self.assertEqual(executed["targets"], job["targets"])
        self.assertEqual(executed["tip_source"], "rigid")
        self.assertEqual(executed["xrkinescope"], cameras.return_value)

    def test_live_launcher_defaults_to_r20(self):

        for flags, expected in [(["--live"], True), (["--gui"], False),
                                (["--live", "--profile", "setup.json"], False),
                                (["--live", "--mac-cameras"], False)]:
            with self.subTest(flags=flags), patch("sys.argv", ["grab", *flags]), \
                    patch("planner_web.serve") as serve:
                collect_rig.main()
                planner = planner_web.Planner(*serve.call_args.args)
                self.assertEqual(planner.point, expected)
                if expected:
                    self.assertFalse(planner.preview.args.live)
                    self.assertEqual(planner.preview.args.profile, collect_rig.DEFAULT)

    def test_recording_options_checked_before_run(self):
        record = dict(mocap=True, controls=False, auxiliary=False)
        req = dict(self.req, record=record)
        with self.assertRaisesRegex(ValueError, "Invalid recording"):
            self.p.dispatch("/check", dict(req, record=dict(record, controls="off")))
        self.ui.collect.return_value = dict(status="checked")
        self.p.dispatch("/check", req)
        with self.assertRaisesRegex(ValueError, "Recording settings"):
            self.p.dispatch("/run", self.req)
        self.ui.collect.return_value = dict(status="complete")
        self.p.dispatch("/run", req)
        for call in self.ui.collect.call_args_list:
            self.assertEqual(call.args[1]["record"], record)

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
    def test_recording_tab_preserves_live_job(self, read):
        self.p.checked = True
        job = self.p.job
        self.p.geom = {"live": True}
        read.return_value = (dict(geometry={}, config={}, snapshot={}), {})
        self.p.phase = "approach"
        with self.p.lock, patch.object(PlannerSession, "describe", return_value={}):
            self.assertEqual(self.p.dispatch("/recording", dict(id="saved")), {"scene": {}})
            with self.assertRaisesRegex(ValueError, "in progress"):
                self.p.dispatch("/refresh", {})
        read.side_effect = ValueError("bad archive")
        with self.assertRaisesRegex(ValueError, "bad archive"):
            self.p.dispatch("/recording", dict(id="../../untrusted"))
        self.assertEqual(self.p.phase, "approach")
        self.assertIs(self.p.job, job)
        self.assertTrue(self.p.checked)
        self.assertEqual(self.p.geom, {"live": True})
        self.ui.collect.assert_not_called()
