"""Offline tests for the one-ball browser workflow. No hardware or cameras."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

import collect_rig
import motion
from planner_session import PlannerSession
import planner_web
import point_profile
import point_replay
import point_trial
import preview
import rig
import xrkinescope
from test_tip_feedback import profile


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

    def measured(self):
        cfg = dict(rig.profile(), point_tip=True, marker_links={"arm_tip": 19},
                   target_limit_kgf=rig.POINT_TARGET, trip_kgf=rig.pins()["max_force_kgf"],
                   slew_kgf_s=1, rounds=1, tip_extension_mm=rig.TIP_EXTENSION_MM)
        cfg.update(point_trial.r20.registration([[0, 0, 106], [-27, 0, -53], [27, 0, -53]], 8))
        bodies = dict(arm_base=[0, 0, 0, 0, 0, 0, 1], arm_tip=[0, 0, -.25],
                      arm_cyl_r20=[.1, 0, -.2, 0, 0, 0, 1])
        return cfg, dict(bodies=bodies, updating=list(bodies))

    def test_failed_fit_missing_trace_and_cached_deploy(self):
        cfg, snap = self.measured()
        ws = self.p.preview
        row = dict(speed=1, start=0, hold=60, release=120, stop=361, goal=[1, 0, 90],
                   path_kgf=[[v]*6+[1] for v in (.4, .4, .2, .15, .1, .1)],
                   prediction=dict(admissible=False, rest=dict(ready=False)))
        with patch("point_trial.snapshot", return_value=(cfg, snap)), \
             patch("point_trial.Search", side_effect=RuntimeError("twin offline")), \
             patch("planning.plan", return_value=dict(trials=[row], speed=1)):
            scene = ws.refresh()
            self.assertEqual(scene["geom"]["markers_mm"]["arm_tip"], [0, 0, -250])
            result = ws.plan(dict(planner="pathway", goals=[row["goal"]], speed=1, rounds=1))
            recalled = ws.recall(result["plan_id"])
            view = self.p.dispatch("/deploy", dict(pathway=True, plan_id=recalled["plan_id"],
                preview_revision=scene["revision"], index=0, speed=1))
            self.assertFalse(view["trials"][0]["frames"])
            expected, _ = motion.motor_table(cfg, row)
            self.ui.collect.side_effect = [dict(status="checked"), dict(status="complete")]
            req = dict(self.req, revision=view["revision"], session=view["session"])
            self.p.dispatch("/check", req)
            self.ui.save_plan.assert_called_once_with(self.p.job, None, "plans")
            self.p.dispatch("/run", req)
            for call in self.ui.collect.call_args_list:
                np.testing.assert_array_equal(call.args[1]["targets"], expected)
            ws.rest_search = Mock()
            ws.rest_search.assess.side_effect = ValueError("Predicted overlap")
            ws.prepare_path(0, dict(row, _trace=dict(poses=np.zeros((4*361, 20, 7)))))
            self.assertIn(0, ws.prepared)
            ws.prepare_path(0, dict(row, _trace=dict(poses=np.zeros((1, 20, 7)))))
            self.assertIsNone(ws.prepared[0][1])

    def test_preview_write_failure_does_not_cancel_check_or_execution(self):

        cfg, snap = self.measured()
        job = point_trial.manual_profile(cfg, snap, rig.geometry(snap["bodies"], cfg), [-1, 0, 90])
        job["trials"][0]["prediction"] = dict(admissible=False, rest=dict(ready=False))
        self.p.job = job
        self.p.pending_plan = (job, np.zeros((4*len(job["targets"]), 20, 7)))
        self.ui.save_plan = collect_rig.save_plan
        self.ui.collect.side_effect = [dict(status="checked"), dict(status="complete")]
        req = dict(self.req, session=job["session"])
        with TemporaryDirectory() as tmp, patch.object(collect_rig, "DATA", Path(tmp)), \
             patch("numpy.savez_compressed", side_effect=OSError("preview write failed")):
            self.assertEqual(self.p.dispatch("/check", req)["status"], "checked")
            saved = Path(tmp)/"plans"/job["session"]/"job.json"
            self.assertEqual(json.loads(saved.read_text())["targets"], job["targets"])
            self.assertEqual(self.p.dispatch("/run", req)["status"], "complete")
        self.assertEqual(self.ui.collect.call_args.args[1]["targets"], job["targets"])

    def test_apply_full_range_preserves_manual_timing(self):
        cfg, snap = self.measured()
        with TemporaryDirectory() as tmp, patch("point_trial.snapshot", return_value=(cfg, snap)):
            self.ui.DATA = Path(tmp)
            rev = self.p.refresh()["revision"]
            manual = self.p.dispatch("/manual", dict(revision=rev, goal=[-1, 0, 90], speed=1))
            values = manual["profile"]["values"]
            values[1][:2] = [3.5, 0]
            with patch("rig.validate", side_effect=AssertionError("unexpected preflight")):
                view = self.p.dispatch("/edit-profile", dict(
                    revision=rev, session=manual["session"], values=values))
            self.assertEqual(view["profile"]["values"], values)
            self.assertEqual(view["profile"]["ticks"], manual["profile"]["ticks"])
            folder = self.ui.DATA / "plans" / self.p.job["session"]
            folder.mkdir(parents=True)
            (folder / "job.json").write_text(json.dumps(self.p.job))
            saved = self.p.job["targets"]
            view = self.p.dispatch("/reuse", dict(revision=rev, parent=self.p.last_edit()))
            self.assertEqual(saved, self.p.job["targets"])
            self.ui.collect.return_value = dict(status="checked")
            self.p.dispatch("/check", dict(revision=rev, session=view["session"], cameras=[]))
            self.assertEqual(self.ui.collect.call_args.args[1]["targets"][120][:2], [3.5, 0])

    def test_no_twin_manual_edit_archive_reuse_and_adapt(self):
        cfg, snap = self.measured()
        with TemporaryDirectory() as tmp, patch("point_trial.snapshot", return_value=(cfg, snap)), \
             patch("point_trial.Search", side_effect=AssertionError("unexpected simulation")):
            self.ui.DATA = Path(tmp)/"grabs"
            rev = self.p.refresh()["revision"]
            manual = self.p.dispatch("/manual", dict(revision=rev, goal=[-1, 0, 90], speed=1))
            values = manual["profile"]["values"]
            values[1][2] = .5
            self.p.dispatch("/edit-profile", dict(revision=rev, session=manual["session"], values=values))
            job = self.p.job
            session, trial = job["session"], job["trials"][0]
            self.assertEqual(job["targets"][120][2], .5)
            folder = Path(tmp)/"archives"/"grab-test"/("grab-"+session)
            folder.mkdir(parents=True)
            summary = dict(mode="execute", simulation=False, status="stopped", session=session,
                           commands=60, wall_ns=1, mocap_frames=60)
            (folder/"summary.json").write_text(json.dumps(summary))
            (folder/"job.json").write_text(json.dumps(job))
            rows = [dict(trial=trial["uuid"], sample=i, monotonic_ns=i*16666667,
                         target_kgf=[.6]*6, measured_kgf=[.4]*6, target_rate_kgf_s=[.2]*6)
                    for i in range(60)]
            (folder/"controls.jsonl").write_text("\n".join(map(json.dumps, rows)))
            (folder/"mocap.jsonl").write_text("\n".join(json.dumps(dict(
                monotonic_ns=r["monotonic_ns"], bodies=snap["bodies"])) for r in rows))
            _, view = point_replay.replay(self.ui.DATA, session)
            self.assertTrue(view["trials"][0]["measured"][0])
            self.assertNotIn("rms_mm", view["recording"])
            for route in ("/reuse", "/adapt"):
                result = self.p.dispatch(route, dict(revision=rev, parent=session))
                self.assertNotEqual(result["session"], session)
                self.assertFalse(result["trials"][0]["frames"])
                self.assertTrue(self.p.job["config"]["require_aux"])
                if route == "/reuse":
                    self.assertEqual(self.p.job["targets"], job["targets"])
                else:
                    self.assertGreater(len(self.p.job["targets"]), len(job["targets"]))
            self.ui.collect.assert_not_called()

            # A repeated round has no prediction of its own. Follow its parent
            # for display only, even when the user reopens it after an edit.
            plan = self.ui.DATA / "plans" / session
            plan.mkdir(parents=True)
            (plan / "job.json").write_text(json.dumps(job))
            poses = np.zeros((len(job["targets"]) * 4, len(point_replay.preview.LENGTHS), 3))
            poses[:, :, 0] = .012
            np.savez(plan / "prediction.npz", poses=poses)
            result = self.p.dispatch("/reuse", dict(revision=rev, parent=session))
            self.assertEqual(result["trials"][0]["planned"][0], [12, 0, 0])
            self.ui.save_plan.assert_called_with(self.p.job, None, "plans")
            repeated = point_trial.repeat_forward(cfg, snap, job["geometry"], self.p.job)
            reference = point_replay.historical_view(self.ui.DATA, repeated, self.p.job)["trials"][0]
            self.assertEqual(reference["trajectory_session"], session)
            self.assertEqual(reference["frames"], result["trials"][0]["frames"])
            repeated["trials"][0]["hold"] += 1
            self.assertFalse(point_replay.historical_view(
                self.ui.DATA, repeated, self.p.job)["trials"][0]["frames"])

            moved = dict(snap, bodies=dict(snap["bodies"], arm_cyl_r20=[.12, 0, -.2, 0, 0, 0, 1]))
            adapted = point_trial.repeat_forward(cfg, moved, rig.geometry(moved["bodies"], cfg), job, rows)
            self.assertNotEqual(adapted["setup"], job["setup"])
            self.assertTrue(adapted["trials"][0]["adaptation"]["placement_changed"])
            self.assertTrue(rig.reviewed_point(adapted))

    def test_legacy_table_without_editor_handles(self):
        cfg, snap = self.measured()
        geom = rig.geometry(snap["bodies"], cfg)
        job = point_trial.manual_profile(cfg, snap, geom, [-1, 0, 90])
        del job["trials"][0]["knots"]
        job["targets"][20][1] += .01
        reused = point_trial.repeat_forward(cfg, snap, geom, job)
        profile = point_profile.describe(reused)
        self.assertEqual(profile["ticks"], [0, 360, 420, 721, 780])
        np.testing.assert_array_equal(point_profile.rebuild(reused, profile["values"]), job["targets"])
        self.assertNotIn("knots", job["trials"][0])

    def test_single_tip_fit_residual_is_diagnostic(self):
        rp = point_trial.rp
        cfg = dict(point_tip=True, marker_links={"arm_tip": len(rp.LENGTHS)-1})
        z = -1000 * rp.LENGTHS.sum() - 5.6
        geom = dict(markers_mm={"arm_tip": [0, 0, z]})
        _, error = rp.rest_fit(cfg, geom)
        self.assertAlmostEqual(error, 5.6, places=4)
        _, residual = rp.rest_fit(dict(cfg, point_tip=False), geom)
        self.assertAlmostEqual(residual, 5.6, places=4)

    def test_pathway_deploy_and_edit_reuse_the_selected_rollout(self):

        cfg = dict(rig.profile(), point_tip=True, marker_links={"arm_tip":19},
                   target_limit_kgf=rig.POINT_TARGET, trip_kgf=rig.pins()["max_force_kgf"],
                   slew_kgf_s=rig.POINT_SLEW, rounds=1)
        cfg.update(point_trial.r20.registration([[0,0,106],[-27,0,-53],[27,0,-53]],8))
        snap = dict(bodies=dict(arm_base=[0,0,0,0,0,0,1], arm_tip=[0,0,-.25],
                                arm_cyl_r20=[.1,0,-.2,0,0,0,1]))
        ws = self.p.preview
        ws.cfg, ws.snap, ws.revision = cfg, snap, "preview"
        ws.geom = rig.geometry(snap["bodies"], cfg)
        engine = object.__new__(point_trial.Search)
        engine.geom, engine.snap, engine.target = ws.geom, snap, None
        engine.program, engine.bias = SimpleNamespace(error=0), 0
        ws.rest_search = engine

        def row(value):
            path = [[v]*6+[1] for v in (value,value,.2,.15,.1,.1)]
            trial = dict(speed=1, hold=60, release=120, path_kgf=path, goal=[-1,0,90])
            table, _ = motion.motor_table(cfg,trial)
            trial["_trace"] = dict(poses=np.zeros((4*len(table),20,7)))
            return trial

        def assess(table, tr, sim, target):
            tr.update(uuid=str(uuid4()), goal_id=str(uuid4()), goal=[-1,0,90],
                      approach=None, repetition=1,
                      prediction=dict(wrapped=False, admissible=False, rest=dict(ready=False)))
            return table, tr, sim["poses"]

        engine.assess = Mock(side_effect=assess)
        with patch("planning.plan",return_value=dict(trials=[row(.25),row(.4)],speed=1)):
            result = self.p.dispatch("/simulation/plan",dict(revision="preview",planner="pathway",
                                     goals=[],speed=1,rounds=1))
        json.dumps(result, allow_nan=False)
        req = dict(index=1, preview_revision="preview", plan_id=result["plan_id"],
                   speed=1, pathway=True, targets=[[0]*6])
        with patch("point_trial.snapshot",side_effect=AssertionError), \
             patch("point_trial.Search",side_effect=AssertionError), \
             patch("twin_compute.compute",side_effect=AssertionError):
            first = self.p.dispatch("/deploy",req)
            self.assertFalse(first["trials"][0]["prediction"]["rest"]["ready"])
            expected, _ = motion.motor_table(cfg,result["trials"][1])
            np.testing.assert_array_equal(self.p.job["targets"],expected)
            self.ui.collect.assert_not_called()
            self.ui.save_plan.assert_not_called()
            self.assertEqual(engine.assess.call_count,2)
            self.assertFalse(self.p.checked)
            with self.assertRaises(ValueError):
                self.p.dispatch("/deploy",dict(req,speed=.5))
            self.assertIsNone(self.p.job)

            values = first["profile"]["values"]
            values[1][0] = values[2][0] = 3.5
            steep = self.p.dispatch("/simulation/edit-path", dict(
                revision="preview", index=1, plan_id=req["plan_id"], values=values))
            req["plan_id"] = steep["plan_id"]
            draft = self.p.dispatch("/deploy", req)
            self.assertEqual(draft["profile"]["ticks"], first["profile"]["ticks"])
            self.assertAlmostEqual(draft["profile"]["values"][1][0], 3.5)
            self.ui.collect.return_value = dict(status="checked")
            self.p.dispatch("/check", dict(revision=draft["revision"],
                                           session=draft["session"], cameras=[]))
            self.assertAlmostEqual(self.ui.collect.call_args.args[1]["targets"][60][0], 3.5)
            self.ui.reset_mock()
            values[1][0] = values[2][0] = .35
            edit = dict(revision="preview",index=1,plan_id=req["plan_id"],values=values)
            with patch("planning.Search",side_effect=AssertionError):
                revised = self.p.dispatch("/simulation/edit-path",edit)
            self.assertEqual(engine.assess.call_count,2)
            with self.assertRaises(ValueError):
                self.p.dispatch("/deploy",req)
            view = self.p.dispatch("/deploy",dict(req,plan_id=revised["plan_id"]))
            np.testing.assert_allclose(view["profile"]["values"],values)
            self.assertTrue(view["trials"][0]["profile_edited"])
            np.testing.assert_array_equal(self.p.job["original_targets"], expected)
            original = expected.copy()
            simulate = dict(edit, plan_id=revised["plan_id"], simulate=True)
            with patch("planning.Search.replay_profile", side_effect=RuntimeError("kole offline")):
                with self.assertRaisesRegex(RuntimeError, "kole offline"):
                    self.p.dispatch("/simulation/edit-path", simulate)
            self.assertEqual(self.p.job["session"], view["session"])
            self.assertNotEqual(view["session"],first["session"])
            expected, _ = motion.motor_table(cfg,revised["trials"][1])
            start = dict(revision=view["revision"], session=view["session"], cameras=[], confirm=True)
            with self.assertRaisesRegex(ValueError,"Check the equipment"):
                self.p.dispatch("/run",start)
            self.ui.collect.side_effect = [dict(status="checked"),dict(status="complete")]
            self.p.dispatch("/check",start)
            self.p.dispatch("/run",start)
            self.ui.save_plan.assert_called_once()
            for call in self.ui.collect.call_args_list:
                np.testing.assert_array_equal(call.args[1]["targets"],expected)
            preview = row(.4)
            preview["path_kgf"] = revised["trials"][1]["path_kgf"]
            preview.update(prediction=dict(wrapped=False), path_ok=False)
            with patch("planning.Search.replay_profile", return_value=preview) as evaluate:
                refreshed = self.p.dispatch("/simulation/edit-path", simulate)
            evaluate.assert_called_once()
            np.testing.assert_array_equal(evaluate.call_args.args[1], expected)
            self.assertFalse(refreshed["trials"][1]["path_ok"])
            self.assertTrue(ws.prepared[1][2]["trials"][0]["frames"])
            self.assertFalse(refreshed["trials"][1].get("profile_edited"))
            np.testing.assert_array_equal(ws.prepared[1][0]["targets"], expected)

            timing = dict(ticks=[0, 30, 60, 210, 270, 330, 390, 450], release=3)
            points = [values[0], [.2]*6, *values[1:]]
            edited = self.p.dispatch("/simulation/edit-path", dict(
                edit, plan_id=refreshed["plan_id"], timing=timing, values=points))
            prepared = self.p.dispatch("/deploy", dict(req, plan_id=edited["plan_id"]))
            self.assertEqual(prepared["profile"]["ticks"], timing["ticks"])
            self.assertEqual(prepared["trials"][0]["frames"], [])
            self.assertEqual(self.p.job["trials"][0]["release"], 210)
            self.assertEqual(len(self.p.job["targets"]), 451)
            np.testing.assert_allclose(np.asarray(self.p.job["targets"])[timing["ticks"]], points)
            np.testing.assert_array_equal(self.p.job["original_targets"], original)

    def test_edit_profile_timing(self):
        cfg, snap = self.measured()
        job = point_trial.manual_profile(cfg, snap, rig.geometry(snap["bodies"], cfg), [-1, 0, 90])
        profile = point_profile.describe(job)
        values = list(profile["values"])
        values.insert(1, [.3]*6)
        timing = dict(ticks=[0, 60, 120, 240, 390, 510, 630, 750, 870], release=5)
        layout = point_profile.edit_timing(profile, timing)
        table = point_profile.rebuild(job, values, timing=timing)
        edited = point_profile.apply_targets(job, table, layout)
        self.assertEqual(point_profile.describe(edited)["ticks"], timing["ticks"])
        self.assertEqual(edited["trials"][0]["hold"], 450)
        self.assertEqual(edited["trials"][0]["release"], 510)
        self.assertEqual(edited["trials"][0]["stop"], 871)
        np.testing.assert_allclose(table[60], .3)
        np.testing.assert_allclose(table[390:511], rig.PRELOAD)
        self.assertEqual(len(job["targets"]), 781)
        rig.validate(edited)
        reverted = point_profile.rebuild(edited, profile["values"], timing=profile)
        np.testing.assert_allclose(reverted, job["targets"])
        for ticks in ([0, 0, 120, 240, 390, 510, 630, 750, 870],
                      [0, 60, 120, 240, 480, 510, 630, 750, 870],
                      [0, 60, 120, 240, 390, 510, 630, 750, 860]):
            with self.assertRaises(ValueError):
                point_profile.rebuild(job, values, timing=dict(timing, ticks=ticks))

    def test_zero_edit_removes_only_rounding_undershoot(self):
        table = np.full((7, 6), .1)
        table[1, :2] = [.0495, .04]
        job = dict(config=dict(slew_kgf_s=.5, speed=1, target_limit_kgf=3.5),
                   trials=[dict(knots=[0, 2, 4, 5, 6], release=4)], targets=table)
        values = np.asarray(point_profile.describe(job)["values"])
        values[1:3, :2] = 0
        result = point_profile.rebuild(job, values)
        self.assertEqual(result[1, 0], 0)
        self.assertLess(result[1, 1], 0)
        values[1, 0] = -.0001
        with self.assertRaises(ValueError):
            point_profile.rebuild(job, values)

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

    def test_tendon_gains_scale_samples_once_with_point_edits(self):
        cfg, snap = self.measured()
        job = point_trial.manual_profile(cfg, snap, rig.geometry(snap["bodies"], cfg), [-1, 0, 90])
        table = np.asarray(job["targets"])
        ticks = np.arange(781)
        table[:, 2] = np.interp(ticks, [0, 120, 180, 240, 420, 660], [.1, .6, .9, 1., 1., .1])
        table[:, 4] = np.interp(ticks, [0, 120, 420, 660], [.1, .3, .3, .1])
        job["targets"] = table.tolist()
        profile = point_profile.describe(job)
        gain = np.array([1, 1, .5, 1, 1.25, 1])
        values = np.array(profile["values"])
        values[1:-2] *= gain
        values[2, 4] += .02
        result = point_profile.rebuild(job, values, gain)
        np.testing.assert_allclose(result[120:421, 2], table[120:421, 2] * .5)
        np.testing.assert_allclose(result[profile["ticks"]], values)
        np.testing.assert_array_equal(result[:, [0, 1, 3, 5]], table[:, [0, 1, 3, 5]])
        np.testing.assert_allclose(result[-60:], rig.PRELOAD)
        np.testing.assert_array_equal(job["targets"], table)
        for bad in ([1]*5, [np.nan]*6, [-1]*6, [np.inf]*6):
            with self.assertRaisesRegex(ValueError, "gain"):
                point_profile.rebuild(job, values, bad)

    def test_apply_demo_reuses_preview_without_search(self):
        cfg = dict(slew_kgf_s=.5, speed=1, target_limit_kgf=2.5)
        table, trial = point_trial.tension(cfg, [-98, -40])
        source = dict(session="demo", config=cfg, trials=[trial], targets=table.tolist())
        self.p.demo_job = source
        poses = self.p.demo_poses = object()
        values = np.asarray(point_profile.describe(source)["values"])
        values = (values - rig.PRELOAD) * .95 + rig.PRELOAD
        with patch.object(point_trial, "Search", side_effect=AssertionError), \
             patch.object(rig, "validate") as validate, patch.object(point_replay, "view") as view:
            self.p.edit_profile(dict(session="demo", values=values.tolist()), demo=True)
        validate.assert_not_called()
        view.assert_called_once_with(self.p.demo_job, poses)
        np.testing.assert_allclose(point_profile.describe(self.p.demo_job)["values"], values)
        np.testing.assert_array_equal(source["targets"], table)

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
    def test_direct_deploy_uses_commands_without_simulating(self, search, view, validate):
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
        self.p.dispatch("/deploy", req)
        search.assert_not_called()
        self.assertIsNone(self.p.job["trials"][0]["approach"])
        self.assertEqual(self.p.job["trials"][0]["source"]["index"], 1)
        self.assertTrue(rig.reviewed_point(self.p.job))
        self.assertFalse(self.p.checked)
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
        job = dict(schema=rig.POINT_PID, session="verified", geometry=self.p.geom, config=dict(speed=1),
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
        self.p.geom = dict(self.p.geom, center_mm=[30, 0, -150], axis=[1, 0, 0],
                           markers_mm={"arm_tip": [0, 0, -230]})
        self.p.snap = {"updated": True}
        self.p.dispatch("/deploy", req)
        self.assertEqual(self.p.job["targets"], job["targets"])
        self.assertEqual(self.p.job["geometry"], self.p.geom)
        self.assertEqual(self.p.job["snapshot"], self.p.snap)
        self.assertTrue(rig.reviewed_point(self.p.job))
        self.assertFalse(self.p.checked)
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

    def test_planning_during_motion_keeps_stop_and_session_independent(self):
        started, finish = Event(), Event()

        def collect(*args):
            started.set()
            self.assertTrue(finish.wait(10))
            self.assertEqual(self.p.heartbeat("hold", 1), b"x")
            return dict(status="stopped")

        self.ui.collect.return_value = dict(status="checked")
        self.p.dispatch("/check", self.req)
        self.ui.collect.side_effect = collect
        ws = self.p.preview
        ws.cfg, ws.snap = self.measured()
        ws.geom, ws.revision = {}, "preview"
        with ThreadPoolExecutor(1) as pool, patch("planning.plan", return_value=dict(trials=[])):
            run = pool.submit(self.p.dispatch, "/run", self.req)
            try:
                self.assertTrue(started.wait(5))
                plan = self.p.dispatch("/simulation/plan", dict(
                    revision="preview", planner="pathway", goals=[], rounds=1, speed=1))
                self.assertEqual(plan["plan_id"], ws.simulation["plan_id"])
                with self.assertRaisesRegex(ValueError, "in progress"):
                    self.p.dispatch("/deploy", dict(pathway=True))
                self.assertEqual(self.p.dispatch("/poll", self.req)["phase"], "Connecting")
                self.p.dispatch("/stop", self.req)
            finally:
                finish.set()
            self.assertEqual(run.result()["status"], "stopped")

    def test_live_path_edits_survive_a_new_search(self):
        ws = self.p.preview
        ws.cfg, ws.snap = self.measured()
        ws.geom = rig.geometry(ws.snap["bodies"], ws.cfg)
        ws.revision = "preview"
        row = dict(speed=1, start=0, hold=60, release=120, stop=361, goal=[1, 0, 90],
                   path_kgf=[[v]*6+[1] for v in (.4, .4, .2, .15, .1, .1)])
        request = dict(revision="preview", planner="pathway", goals=[row["goal"]], rounds=1, speed=1)
        with patch("planning.plan", side_effect=[dict(trials=[row]), dict(trials=[])]):
            plan = self.p.dispatch("/simulation/plan", request)
            view = self.p.dispatch("/deploy", dict(pathway=True, plan_id=plan["plan_id"],
                                   preview_revision="preview", index=0, speed=1))
            latest = self.p.dispatch("/simulation/plan", request)
        values = view["profile"]["values"]
        values[1][0] = values[2][0] = .35
        edit = dict(session=view["session"], revision=view["revision"], values=values)
        with ws.lock:
            revised = self.p.dispatch("/edit-deployed-path", edit)
        self.assertNotEqual(revised["session"], view["session"])
        np.testing.assert_allclose(revised["profile"]["values"], values)
        self.assertEqual(ws.simulation, latest)
        with self.assertRaisesRegex(ValueError, "Setup changed"):
            self.p.dispatch("/edit-deployed-path", edit)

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

    def test_switch_workspace(self):
        with TemporaryDirectory() as tmp:
            self.ui.DATA = Path(tmp) / "grasp-planner"
            drive = Path(tmp) / "USB disk"
            drive.mkdir()
            with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=str(drive))):
                result = self.p.dispatch("/workspace", {})
            self.assertEqual(result["workspace"], str(drive.resolve()))
            self.assertEqual(self.p.history.call_count, 2)
            self.assertEqual(self.p.dispatch("/workspace", {"reset": True})["workspace"], str(self.ui.DATA))

    def test_tracking_binds_current_profile_and_control_mode(self):

        self.p.job = job = profile()
        tracking = job.pop("feedback")
        req = dict(self.req, session=job["session"], settings=tracking["settings"])
        with patch("twin_compute.compute", return_value=dict(
                tracking=tracking, seconds=1, compute="kole")) as compute:
            req["tracking"] = self.p.dispatch("/prepare-tracking", req)["token"]
            self.assertEqual(compute.call_args.kwargs["targets"], job["targets"])
        self.ui.collect.side_effect = [dict(status="checked"), dict(status="complete")]
        self.p.dispatch("/check", req)
        with self.assertRaisesRegex(ValueError, "Control mode"):
            self.p.dispatch("/run", dict(req, tracking=None))
        with self.assertRaisesRegex(ValueError, "Prepare tracking"):
            self.p.dispatch("/run", dict(req, tracking="expired"))
        self.p.dispatch("/run", req)
        for call in self.ui.collect.call_args_list:
            self.assertEqual(call.args[1]["feedback"], tracking)
        self.assertNotIn("feedback", job)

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
