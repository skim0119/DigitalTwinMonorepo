"""Exercise the physical session contract without a network or motor device."""

from contextlib import redirect_stdout
from io import StringIO
import sys
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

import rig
import pi_run
import collect_rig
from collect_rig import TestController, TestTime, exchange
from index_session import index, nearest
from playback import Playback, Halt, table
from rig_plan import scene, fixture, rest_fit, Program
from target import axis


def make_job():
    cfg, snap = fixture()
    cfg.update(rounds=1, goals=[cfg["goals"][0]])
    t = np.full((125, 6), rig.PRELOAD)
    t[:, 0] += np.interp(np.arange(len(t)), [0, 20, 40, 60], [0, 0.4, 0.4, 0])
    return dict(
        schema="grab-cylinder/1",
        session=str(uuid4()),
        setup=str(uuid4()),
        config=cfg,
        units="kgf_motor_order",
        mapping=rig.motor_order(),
        geometry=rig.geometry(snap["bodies"], cfg),
        snapshot=snap,
        targets=t.tolist(),
        rate=rig.RATE,
        trials=[
            dict(
                uuid=str(uuid4()),
                goal_id=str(uuid4()),
                goal=cfg["goals"][0],
                repetition=1,
                start=0,
                hold=20,
                release=40,
                stop=len(t),
                prediction=dict(wrapped=False, admissible=True, rest={"ready": True}),
            )
        ],
    )


class TestRig(unittest.TestCase):
    def test_recording_failure_and_missing_workspace(self):
        job = make_job()
        job["config"]["cameras"] = []
        with TemporaryDirectory() as tmp, patch.object(collect_rig, "WORKSPACE", Path(tmp) / "USB"), \
             patch.object(collect_rig, "exchange", side_effect=RuntimeError("connection lost")) as exchange:
            with self.assertRaisesRegex(ValueError, "disconnected"):
                collect_rig.collect("execute", job, None)
            exchange.assert_not_called()
            collect_rig.WORKSPACE.mkdir()
            with self.assertRaisesRegex(RuntimeError, "connection lost"):
                collect_rig.collect("execute", job, None)
            folder, = (collect_rig.WORKSPACE / "recordings").iterdir()
            self.assertEqual(json.loads((folder / "session.json").read_text())["status"], "failed")

    def test_recording_workspace(self):
        import point_replay
        job = make_job()
        job.update(xrkinescope=["usb"])
        job["config"].update(cameras=[], point_tip=True)
        uid = job["session"]
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "USB disk"
            data.mkdir()
            raw = Path(tmp) / "archives" / "grab-archive" / ("grab-" + uid)
            raw.mkdir(parents=True)

            def exchange(mode, request):
                folder, = (data / "recordings").iterdir()
                self.assertEqual(json.loads((folder / "session.json").read_text())["status"], "recording")
                self.assertIn((("start", "usb", folder / "video"), {}), api.call_args_list)
                (folder / "video" / "sample.mp4").write_bytes(b"clip")
                report = dict(session=uid, wall_ns=1, closed_ns=2, status="stopped",
                              mode=mode, simulation=False, mocap_frames=0)
                (raw / "job.json").write_text(json.dumps(request))
                (raw / "summary.json").write_text(json.dumps(report))
                (raw.parent / "SHA256SUMS").write_text("".join(
                    f"{collect_rig.archive_staging.digest(f)}  {raw.name}/{f.name}\n" for f in raw.iterdir()))
                return report

            with patch.object(collect_rig, "WORKSPACE", data), \
                 patch.object(collect_rig, "exchange", exchange), \
                 patch.object(collect_rig.archive_staging, "archive", return_value=raw.parent), \
                 patch("xrkinescope.request") as api:
                api.side_effect = [
                    dict(cameras=[dict(id="usb", recording=False)]),
                    dict(changed=True, serverDate=1, customDestination=True),
                    dict(cameras=[dict(id="usb", recording=True, takeId="a")]),
                    dict(takeId="a"), dict(changed=True)]
                collect_rig.collect("execute", job, None)
            folder, = (data / "recordings").iterdir()
            self.assertNotIn("stopped", folder.name)
            self.assertEqual((folder / "video" / "sample.mp4").read_bytes(), b"clip")
            meta = json.loads((folder / "session.json").read_text())
            self.assertEqual((meta["status"], meta["archive"]), ("stopped", "verified"))
            self.assertEqual([p for _, p in point_replay.recordings(data)], [folder])
            self.assertFalse(list(point_replay.recordings(data.parent / "grasp-planner")))

    def test_grasp_folders_and_archive_recovery(self):
        import point_replay
        from index_session import catalog, move_recording, organize

        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "grasp-planner"
            for mode in ("check", "execute"):
                job = make_job()
                job["config"]["point_tip"] = True
                uid = job["session"]
                folder = data.parent / "archives" / ("grab-" + uid + "-test") / ("grab-" + uid)
                folder.mkdir(parents=True)
                summary = dict(session=uid, wall_ns=1, status="stopped", mode=mode, simulation=False)
                (folder / "summary.json").write_text(json.dumps(summary))
                (folder / "job.json").write_text(json.dumps(job))
                (folder / "controls.jsonl").touch()
                manifest = folder.parent / "SHA256SUMS"
                manifest.write_text("".join(
                    f"{collect_rig.archive_staging.digest(f)}  {folder.name}/{f.name}\n"
                    for f in folder.iterdir()))
                target = organize(folder, data)
                self.assertEqual(organize(folder, data), target)
                self.assertEqual(target.parent.name, "checks" if mode == "check" else "recordings")
                self.assertFalse((folder / "alignment.csv").exists())
            catalog(data)
            self.assertEqual(len((data / "recordings.csv").read_text().splitlines()), 2)
            self.assertTrue((target / "alignment.csv").exists())
            self.assertEqual([p for _, p in point_replay.recordings(data)], [target])
            with self.assertRaises(ValueError):
                move_recording(data, "../checks")
            with patch("index_session.catalog", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    move_recording(data, uid)
            self.assertTrue(target.is_dir())
            move_recording(data, uid)
            self.assertFalse(target.exists())
            self.assertTrue((folder / "summary.json").is_file())
            self.assertEqual(organize(folder, data), data / "trash" / target.name)
            self.assertEqual(list(point_replay.recordings(data)), [])
            self.assertNotIn(uid, (data / "recordings.csv").read_text())
            move_recording(data, uid, restore=True)
            self.assertEqual([p for _, p in point_replay.recordings(data)], [target])
            self.assertIn(uid, (data / "recordings.csv").read_text())

    def test_laptop_video(self):
        job = make_job()
        job["config"]["cameras"] = []
        uid = job["session"]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / ("grab-" + uid)
            archive.mkdir()
            video = root / "drive" / archive.name
            video.mkdir(parents=True)
            events = []

            def control(action, session=None):
                events.append((action, session))
                return (
                    dict(session=session, cameras=["arm_webcam_left"])
                    if action == "status"
                    else dict(session=session, folder=str(video), cameras={})
                )

            with (
                patch.object(collect_rig, "camera_request", control),
                patch.object(
                    collect_rig, "camera_clock", return_value={"pi_minus_mac_ns": 42}
                ),
                patch.object(collect_rig.archive_staging, "archive", return_value=root),
                patch.object(collect_rig, "organize", return_value=archive),
                patch.object(collect_rig, "exchange") as exchange,
                redirect_stdout(StringIO()),
            ):
                exchange.return_value = dict(
                    session=uid, closed_ns=123, status="captured", mocap_frames=5
                )
                collect_rig.collect("capture", job, None, True)
                self.assertEqual((archive / "laptop-video").resolve(), video.resolve())
                self.assertEqual(
                    json.loads((video / "clock.json").read_text())["pi_minus_mac_ns"],
                    42,
                )
                self.assertEqual(
                    events, [("status", None), ("start", uid), ("stop", uid)]
                )
                exchange.side_effect = RuntimeError("Pi unavailable")
                with self.assertRaisesRegex(RuntimeError, "Pi unavailable"):
                    collect_rig.collect("capture", job, None, True)
                self.assertEqual(events[-2:], [("start", uid), ("stop", uid)])

    def setUp(self):
        self.job = make_job()
        self.ctrl = TestController()
        self.clock = TestTime()
        self.runner = Playback(
            self.job, self.ctrl, lambda: self.job["geometry"], lambda: None, self.clock
        )

    def test_registration(self):
        cfg, s = fixture()
        cfg["center_in_body_mm"] = [10, 0, 0]
        cfg["axis_in_body"] = [1, 0, 0]
        s["bodies"][cfg["cylinder"]][3:] = [0, 0, 2**-0.5, 2**-0.5]
        geom = rig.geometry(s["bodies"], cfg)
        np.testing.assert_allclose(geom["center_mm"], [50, 65, -100], atol=1e-9)
        np.testing.assert_allclose(axis(scene(cfg, geom)), [0, 1, 0], atol=1e-8)
        geom["markers_mm"]["arm_tip"] = [25, 8, -267]
        _, residual = rest_fit(cfg, geom)
        self.assertGreater(residual, 5)
        geom["markers_mm"]["arm_tip"] = [25, 8, -258]
        angles, error = rest_fit(cfg, geom)
        self.assertGreater(abs(angles).max(), 0.001)
        self.assertLess(error, 1.0)
        self.assertEqual(rig.radius("arm_cyl_30mm"), 30)

    def test_feasible_ramp_before_solving(self):
        cfg = self.job["config"]
        cfg.update(target_limit_kgf=1.5, trip_kgf=2, slew_kgf_s=0.7, speed=0.8)
        p = Program(cfg, self.job["geometry"])
        from policy import MOTOR

        a = (
            p.commands(None, np.array([45, 200, 1, 1, 180, 1, 180, 49, 60]))
            * MOTOR["force_kgf_per_step"]
        )
        self.assertGreater(p.stretch, 1)
        self.assertEqual(len(a), p.grab)
        self.assertAlmostEqual(a[-1, 2], 1.5)
        self.assertAlmostEqual(a[-1, 0], 0.1)
        self.assertLessEqual(abs(np.diff(a, axis=0)).max() * 60, 0.700001)

    def test_wire_validation(self):
        for key, value in (
            ("rate", 15),
            ("units", "steps"),
            ("session", "../output"),
            ("mapping", list(range(6))),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rig.validate(dict(self.job, **{key: value}))
        for idx, value in ((-1, 0.11), (25, 0.9), (10, float("nan")), (30, 7)):
            bad = deepcopy(self.job)
            bad["targets"][idx][0] = value
            with self.assertRaises(ValueError):
                rig.validate(bad)
        with self.assertRaises(ValueError):
            rig.check_config(rig.profile())

    def test_reviewed_ramp_after_slow_phase_report(self):
        # Use the fixture's validated force table with the single-grasp dispatch.
        self.job["schema"] = rig.POINT_PID
        self.job["trials"][0]["operator_review"] = True
        self.runner.progress = lambda run: (
            self.clock.sleep(0.015) if run.phase == "approach" else None
        )
        self.assertEqual(self.runner.execute(), "complete")
        rows = self.runner.log
        for a, b in zip(rows, rows[1:]):
            elapsed = (b["monotonic_ns"] - a["monotonic_ns"]) * 1e-9
            change = np.subtract(b["target_kgf"], a["target_kgf"])
            self.assertLessEqual(abs(change).max(), self.job["config"]["slew_kgf_s"] * elapsed + 1e-6)

    def test_force_order_complete_attempt(self):
        self.assertEqual(self.runner.execute(), "complete")
        self.assertTrue(self.ctrl.stopped)
        self.assertEqual(len(self.runner.completed), 1)
        t = list(table(self.job, self.runner))[0]
        self.assertEqual(t["status"], "completed")
        self.assertIsNone(t["grasp_outcome"])
        self.assertAlmostEqual(self.runner.log[30]["target_kgf"][0], 0.5)
        self.assertEqual(self.runner.log[-1]["target_kgf"], [0.1] * 6)
        self.assertIn("motor_steps", self.runner.log[-1])
        self.assertGreater(t["events_ns"]["release"], t["events_ns"]["hold"])

    def test_preflight_no_motion(self):
        self.runner.preflight()
        self.assertEqual(self.ctrl.sent, 0)
        self.ctrl.loads[0] = 0.3
        with self.assertRaises(Halt):
            self.runner.execute()
        self.assertEqual(self.ctrl.sent, 0)
        self.assertTrue(self.ctrl.stopped)

    def test_read_only_preload_inspection_never_commands(self):
        self.ctrl.loads[2] = 0.05
        self.runner.inspect_preload()
        self.assertFalse(self.runner.stable())
        self.assertEqual(self.ctrl.sent, 0)
        self.ctrl.loads[:2] = [-0.01, 0.25]
        np.testing.assert_allclose(self.runner.inspect_preload()[:2], [-0.01, 0.25])
        self.assertEqual(self.ctrl.sent, 0)

    def test_shifted_start_rejected(self):
        pose = deepcopy(self.job["geometry"])
        pose["markers_mm"]["arm_tip"][0] += 8
        self.runner.read_pose = lambda: pose
        with self.assertRaises(ValueError):
            self.runner.execute()
        self.assertEqual(self.ctrl.sent, 0)

    def reviewed_runner(self, delay):
        import cylinder_r20

        cfg = self.job["config"]
        cfg.update(cylinder_r20.registration([[0, 0, 106], [-27, 0, -53], [27, 0, -53]], 8))
        cfg.update(point_tip=True, marker_links={"arm_tip": 19}, marker_offsets_mm={},
                   target_limit_kgf=rig.POINT_TARGET, trip_kgf=rig.pins()["max_force_kgf"],
                   slew_kgf_s=1, speed=1, goals=[[1, -60, 90]])
        bodies = dict(arm_base=[0, 0, 0, 0, 0, 0, 1], arm_tip=[0, 0, -.25],
                      arm_cyl_r20=[.1, 0, -.2, 0, 0, 0, 1])
        geom = rig.geometry(bodies, cfg)
        self.job.update(schema=rig.POINT_PID, snapshot=dict(bodies=bodies), geometry=geom,
                        tip_reference_mm=[[0, 0, -250]] * len(self.job["targets"]))
        self.job["trials"][0].update(operator_review=True, goal=cfg["goals"][0])
        for row in self.job["targets"]:
            row[0] = rig.PRELOAD + (row[0] - rig.PRELOAD) / 2

        def pose():
            if self.ctrl.sent:
                raise RuntimeError("Mocap offline")
            return dict(geom, center_mm=[120, 0, -200], axis=[1, 0, 0],
                        markers_mm={"arm_tip": [12, 0, -250]})

        def action():
            if self.ctrl.sent == 15:
                self.clock.sleep(delay)

        return Playback(self.job, self.ctrl, pose, action, self.clock)

    def test_fixed_profile_without_mocap(self):
        from unittest.mock import Mock

        self.reviewed_runner(0)
        self.job["config"]["trim_preload"] = True
        for mode, frames in (("check", []), ("execute", []), ("execute", [self.job["snapshot"]])):
            if mode == "execute":
                self.job["record"] = dict(mocap=bool(frames), controls=False, auxiliary=False)
            with self.subTest(mode=mode, frames=len(frames)), TemporaryDirectory() as tmp:
                ctrl = TestController()
                ctrl.loads[0] = .06
                with (
                    patch("pi_run.open_controller", return_value=ctrl),
                    patch("experiment_runner.auxiliary.Auxiliary") as auxiliary,
                    patch("pi_run.Playback", side_effect=lambda *a: Playback(*a, TestTime())),
                ):
                    mocap = Mock(frames=frames, error=None if frames else "No stream")
                    auxiliary.return_value.samples = [(time.monotonic(), dict(raw=1, kg=0.0))]
                    report = pi_run.run_capture(self.job, mocap, lambda: None, Path(tmp), mode)
                    mocap.snapshot.assert_not_called()
                    mocap.recent.assert_not_called()
                self.assertEqual(report["status"], "checked" if mode == "check" else "complete", report)
                self.assertEqual(ctrl.sent > 0, mode == "execute")
                self.assertTrue(ctrl.stopped)
                self.assertEqual(report["mocap_frames"], len(frames))
                if mode == "execute":
                    plan = json.loads((Path(tmp) / "planning.json").read_text())
                    self.assertEqual(len(plan["commands"]), ctrl.sent)
                    self.assertEqual(plan["targets"], self.job["targets"])
                for name in ("controls", "auxiliary", "mocap", "timing"):
                    expected = name != "timing" if mode == "check" else bool(frames) and name in ("mocap", "timing")
                    self.assertEqual((Path(tmp) / (name + ".jsonl")).exists(), expected, name)
                if frames:
                    row = json.loads((Path(tmp) / "timing.jsonl").read_text().splitlines()[0])
                    self.assertEqual(set(row), {"trial", "sample", "monotonic_ns"})

    def test_feedback_still_requires_pose_before_motion(self):
        self.reviewed_runner(0)
        self.job["feedback"] = True

        def unavailable():
            raise RuntimeError("No fresh pose")

        runner = Playback(self.job, self.ctrl, unavailable, lambda: None, self.clock)
        with self.assertRaisesRegex(RuntimeError, "No fresh pose"):
            runner.execute()
        self.assertEqual(self.ctrl.sent, 0)
        self.assertTrue(self.ctrl.stopped)

    def test_reviewed_shift_dropout_and_short_stall(self):
        runner = self.reviewed_runner(.21)
        self.assertEqual(runner.execute(), "complete")
        self.assertAlmostEqual(runner.log[15]["sample"] - runner.log[14]["sample"], 1)
        self.assertTrue(self.ctrl.stopped)

    def test_reviewed_manual_profile_preserves_fast_targets(self):
        runner = self.reviewed_runner(0)
        tr = self.job["trials"][0]
        self.job["config"]["speed"] = .5
        self.job["targets"][10][0] += .02
        with self.assertRaisesRegex(ValueError, "verified slew"):
            rig.validate(self.job)
        tr["edited_from"] = str(uuid4())
        np.testing.assert_array_equal(rig.validate(self.job), self.job["targets"])
        playback = Playback(self.job, self.ctrl, runner.read_pose, runner.action, self.clock)
        self.assertEqual(playback.execute(), "complete")
        tr["operator_review"] = False
        with self.assertRaisesRegex(ValueError, "verified slew"):
            rig.validate(self.job)
        tr["operator_review"] = True
        self.job["targets"][10][0] = rig.POINT_TARGET + .1
        with self.assertRaisesRegex(ValueError, "tension range"):
            rig.validate(self.job)

    def test_playback_and_logging_without_simulation(self):
        self.reviewed_runner(0)
        self.job.pop("tip_reference_mm")
        self.job["trials"][0].pop("prediction")
        runner = Playback(self.job, self.ctrl, lambda: self.job["geometry"],
                          lambda: None, self.clock)
        self.assertEqual(runner.execute(), "complete")
        self.assertEqual(next(table(self.job, runner))["predicted"], {})
        self.job["tip_reference_mm"] = [[1, 2]]
        self.job["config"]["speed"] = .25
        with self.assertRaisesRegex(ValueError, "ramp speed"):
            rig.validate(self.job)

    def test_failed_prediction_does_not_override_real_settle(self):
        self.job["trials"][0]["prediction"] = dict(admissible=False, rest=dict(ready=False))
        rig.validate(self.job)

        def fail_to_unload():
            if self.ctrl.sent > 100:
                self.ctrl.loads[:] = .3

        self.runner.action = fail_to_unload
        with self.assertRaisesRegex(Halt, "preload and rest"):
            self.runner.execute()
        self.assertFalse(self.runner.completed)

    def test_reviewed_long_stall(self):
        with self.assertRaisesRegex(Halt, "250 ms"):
            self.reviewed_runner(.26).execute()
        self.assertEqual(self.ctrl.sent, 15)
        self.assertTrue(self.ctrl.stopped)

    def test_forward_path_reports_proximity_and_rejects_invalid_tracking(self):
        geom = dict(r20_balls_mm=[[0, 0, 0], [100, 0, 0], [0, 100, 0]])
        path = [[0, 0, 75], [0, 0, 24.6], [0, 0, 80]]
        self.assertAlmostEqual(rig.check_point_path(path, geom), 24.6)
        with self.assertRaisesRegex(ValueError, "Invalid tip"):
            rig.check_point_path([[0, 0, np.nan]], geom)

    def test_close_marker_alone_does_not_stop_forward_playback(self):
        pose = deepcopy(self.job["geometry"])
        tip = np.array(pose["markers_mm"]["arm_tip"])
        pose["r20_balls_mm"] = (tip + [[60, 0, 0], [0, 90, 0], [0, 0, 90]]).tolist()

        def read_pose():
            if self.ctrl.sent == 2:
                pose["markers_mm"]["arm_tip"] = (tip + [35.4, 0, 0]).tolist()
            return pose

        self.runner.read_pose = read_pose
        self.assertEqual(self.runner.execute(), "complete")
        self.assertGreater(self.ctrl.sent, 2)

    def test_slack_tendon_retains_negative_reading(self):
        runner = self.reviewed_runner(0)
        runner.table[:, 1] = np.interp(np.arange(len(runner.table)), [0, 10, 40, 50],
                                       [rig.PRELOAD, 0, 0, rig.PRELOAD])

        def inject_offset():
            if self.ctrl.sent == 20:
                self.ctrl.loads[1] = -0.030751874220716284

        runner.action = inject_offset
        self.assertEqual(runner.execute(), "complete")
        self.assertEqual(runner.log[20]["target_kgf"][1], 0)
        self.assertEqual(runner.log[20]["measured_kgf"][1], -0.030751874220716284)

    def test_nonfinite_sensor_still_stops_playback(self):
        runner = self.reviewed_runner(0)

        def inject_fault():
            if self.ctrl.sent == 20:
                readings = self.ctrl.status()
                readings[1] = (-np.inf, 0, 0)
                self.ctrl.status = lambda: readings

        runner.action = inject_fault
        with self.assertRaisesRegex(Halt, "Invalid feedback"):
            runner.execute()
        self.assertEqual(self.ctrl.sent, 20)
        self.assertTrue(self.ctrl.stopped)

    def test_force_trip(self):
        def action():
            if self.ctrl.sent == 15:
                self.ctrl.loads[3] = self.job["config"]["trip_kgf"]

        self.runner.action = action
        with self.assertRaises(Halt):
            self.runner.execute()
        self.assertEqual(self.ctrl.sent, 15)
        self.assertTrue(self.ctrl.stopped)
        self.assertEqual(list(table(self.job, self.runner))[0]["status"], "partial")

    def test_release_from_zero_and_loaded_tendons(self):
        self.runner.table[:, 1] = np.maximum(0, 0.2 - self.runner.table[:, 0])
        self.runner.action = lambda: "release" if self.ctrl.sent == 22 else None
        self.assertEqual(self.runner.execute(), "released")
        rows = np.array([r["target_kgf"] for r in self.runner.log])
        self.assertEqual(rows[:, 1].min(), 0)
        np.testing.assert_allclose(rows[-1], rig.PRELOAD)

    def test_release_on_request(self):
        self.runner.action = lambda: "release" if self.ctrl.sent == 22 else None
        self.assertEqual(self.runner.execute(), "released")
        self.assertEqual(self.runner.log[-1]["target_kgf"], [0.1] * 6)
        self.assertEqual(self.runner.completed, [])
        self.assertTrue(self.ctrl.stopped)

    def test_operator_loss(self):
        self.runner.action = lambda: "stop" if self.ctrl.sent == 15 else None
        with self.assertRaises(Halt):
            self.runner.execute()
        self.assertEqual(self.ctrl.sent, 15)

    def test_feedback_latency_does_not_accumulate_as_ramp_delay(self):
        def pose():
            self.clock.sleep(0.0023)
            return self.job["geometry"]

        self.runner.read_pose = pose
        self.assertEqual(self.runner.execute(), "complete")
        log = [r for r in self.runner.log if r["sample"] is not None]
        for row in log[:-1]:
            seconds = (row["monotonic_ns"] - log[0]["monotonic_ns"]) / 1e9
            self.assertAlmostEqual(row["sample"] / rig.RATE, seconds, places=6)

    def test_stream_delay(self):
        def action():
            if self.ctrl.sent == 15:
                self.clock.sleep(0.15)

        self.runner.action = action
        with self.assertRaises(Halt):
            self.runner.execute()
        self.assertEqual(self.ctrl.sent, 15)

    def test_stale_pose(self):
        m = pi_run.MotionCapture()
        m.frames = [
            dict(
                monotonic_ns=time.monotonic_ns(), bodies=self.job["snapshot"]["bodies"]
            )
        ] * 2
        names = rig.required(self.job["config"])
        m.changed = {k: time.monotonic_ns() for k in names}
        m.recent(names)
        m.changed["arm_tip"] -= int(5e8)
        with self.assertRaisesRegex(RuntimeError, "arm_tip"):
            m.recent(names)

    def test_discovery_excludes_r20_and_requires_one_free_point(self):
        tracker = pi_run.PointTip(
            {"r20_markers_mm": [[100, 0, 0], [150, 0, 0], [200, 0, 0]]}
        )
        frame = [0, 0, 0, 0, 0, 0, 1]
        bodies = dict(arm_base=frame, arm_cyl_r20=frame)
        raw = np.asarray(
            [[x, 0, 0] for x in (0.10, 0.15, 0.20, 0.24, 0.26)], dtype="<f4"
        )
        self.assertIsNone(tracker.update(raw.tobytes(), 0, bodies))
        self.assertAlmostEqual(tracker.update(raw[:-1].tobytes(), 1, bodies)[0], 0.24)

    def test_single_ball_excludes_fixed_points_and_ambiguity(self):
        tracker = pi_run.PointTip([0.01, 0.02, 1.00])

        def frame(*xs):
            return np.array([[x, 0.02, 1.0] for x in xs], dtype="<f4").tobytes()

        self.assertIsNone(tracker.update(frame(0.01, 0.025), 0))
        self.assertAlmostEqual(tracker.update(frame(0.01, 0.075), 0)[0], 0.01)
        self.assertIsNone(tracker.update(frame(0.012, 0.013, 0.025), 3_000_000))
        self.assertIsNone(tracker.update(frame(0.075), 15_000_000))
        self.assertAlmostEqual(
            tracker.update(frame(0.013, 0.075), 18_000_000)[0], 0.013
        )
        self.assertIsNone(tracker.update(frame(0.014, 0.025), 250_000_000))
        self.assertIsNone(tracker.update(frame(.075, .14), 260_000_000))
        self.assertAlmostEqual(tracker.update(frame(.075, .15), 270_000_000)[0], .15)
        self.assertEqual(tracker.reacquired, 1)

    def test_stationary_gate_and_moving_fixture(self):
        tracker = pi_run.PointTip(dict(tip_m=[.2, 0, 0], r20_markers_mm=[[220, 0, 0]]))
        frame = [0, 0, 0, 0, 0, 0, 1]
        bodies = dict(arm_base=frame, arm_cyl_r20=frame)

        def update(t, *xs):
            raw = np.array([[x, 0, 0] for x in xs], dtype="<f4")
            return tracker.update(raw.tobytes(), t * 1_000_000, bodies)

        self.assertIsNone(update(0, .22, .251))
        self.assertAlmostEqual(update(10, .22, .249)[0], .249)
        bodies["arm_cyl_r20"] = [.03, *frame[1:]]
        self.assertIsNone(update(300, .25))
        self.assertIsNone(update(310, .25, .14))
        self.assertAlmostEqual(update(320, .25, .143)[0], .143)

    def test_auto_prefers_rigid_tip_and_preserves_extra_bodies_through_dropout(self):
        self.reviewed_runner(0)
        bodies = self.job["snapshot"]["bodies"]
        seed = bodies["arm_tip"]
        cloud = np.array(seed, "<f4").tobytes()
        m = pi_run.MotionCapture(seed)

        def frame(ns, names):
            pose = SimpleNamespace(position=SimpleNamespace(x=0, y=0, z=-.25),
                                   orientation=SimpleNamespace(x=0, y=0, z=0, w=1))
            return SimpleNamespace(
                header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=ns)),
                poses=[SimpleNamespace(name=k, pose=pose) for k in names])

        m.accept(frame(1, []), cloud)
        self.assertEqual(m.frames[-1]["tip_source"], "single")
        rigid = frame(2, ["arm_tip", "arm_L1", "arm-extra"])
        m.pair(rigid)
        sample = m.frames[-1]
        self.assertEqual(sample["tip_source"], "rigid")
        self.assertEqual(sample["bodies"]["arm_tip"], [*seed, 0, 0, 0, 1])
        self.assertEqual(rig.geometry({**bodies, **sample["bodies"]}, self.job["config"]),
                         self.job["geometry"])
        m.pair(frame(3, ["arm_L1", "arm-extra"]))
        m.accept(frame(4, ["arm_L1", "arm-extra"]), cloud)
        self.assertFalse(m.frames[-1]["tip_valid"])
        self.assertEqual(set(m.frames[-1]["bodies"]), {"arm_L1", "arm-extra"})
        with self.assertRaisesRegex(ValueError, "arm_tip is visible"):
            pi_run.MotionCapture(seed, "single").accept(rigid, cloud)
        pinned = pi_run.MotionCapture(seed, "rigid")
        pinned.accept(rigid)
        self.assertEqual(pinned.frames[-1]["bodies"], sample["bodies"])

    def test_pair_single_tip_with_exact_pose_frame(self):
        m = pi_run.MotionCapture([0.01, 0.02, 1.0])

        def header(ns):
            return SimpleNamespace(
                stamp=SimpleNamespace(sec=int(time.time()), nanosec=ns)
            )

        pose = SimpleNamespace(header=header(10), poses=[])
        cloud = SimpleNamespace(
            header=header(11), data=np.array([0.01, 0.02, 1.0], "<f4").tobytes()
        )
        m.pair(pose)
        m.pair(cloud)
        self.assertFalse(m.frames)
        m.pair(SimpleNamespace(header=cloud.header, poses=[]))
        np.testing.assert_allclose(m.frames[-1]["bodies"]["arm_tip"], [0.01, 0.02, 1.0])

    def test_light_preload_before_normal_checks(self):
        self.job["config"]["trim_preload"] = True
        self.ctrl.loads[:] = [0.14] * 6
        self.assertEqual(self.runner.execute(), "complete")
        self.assertEqual(self.runner.log[0]["phase"], "preload")
        self.assertTrue(self.ctrl.stopped)

    def test_trim_tolerates_preload_transients_and_signed_noise(self):
        self.job["config"]["trim_preload"] = True
        self.ctrl.loads[:] = [-0.01, 0.02, 0.13, 0.21, 0.07, 0.13]
        command = self.ctrl.command

        def transient(*args, **kwargs):
            command(*args, **kwargs)
            if self.ctrl.sent == 12:
                self.ctrl.loads[3] = 0.22005617330873212

        self.ctrl.command = transient
        self.assertEqual(self.runner.execute(), "complete")
        self.assertLess(self.runner.log[0]["measured_kgf"][0], 0)
        self.assertGreater(self.runner.log[12]["measured_kgf"][3], 0.22)
        self.assertTrue(all(min(row["target_kgf"]) >= 0 for row in self.runner.log))

    def test_trim_rejects_force_trip(self):
        self.job["config"]["trim_preload"] = True
        self.ctrl.loads[1] = self.job["config"]["trip_kgf"]
        with self.assertRaises(Halt):
            self.runner.execute()
        self.assertEqual(self.ctrl.sent, 0)
        self.assertTrue(self.ctrl.stopped)

    def test_alignment(self):
        times = [1000, 3000, 8000]
        self.assertEqual(
            [i for i, _ in nearest(times, [0, 2999, 3100, 8100])], [0, 1, 1, 2]
        )
        self.assertAlmostEqual(nearest(times, [3100])[0][1], -0.0001)
        self.assertEqual(nearest([], [10]), [("", "")])

    def test_transport(self):
        # Real local pipes, heartbeat and a simulated remote status line.
        cmd = [
            sys.executable,
            "-u",
            "-c",
            'import json,sys; j=json.loads(sys.stdin.buffer.readline()); assert sys.stdin.buffer.read(1)==b"."; '
            'print(\'@{"phase":"preflight","remaining":1,"trial":0}\'); '
            'print(json.dumps(dict(status="checked",session=j["session"])))',
        ]
        with patch("collect_rig.remote", return_value=cmd), redirect_stdout(StringIO()):
            result = exchange("check", self.job)
        self.assertEqual(result["session"], self.job["session"])
        self.assertEqual(result["status"], "checked")

    def test_pi_capture_and_failure(self):
        class Stub:
            def __init__(self):
                self.worker = self.done = self
                self.samples = []

            def start(self):
                self.samples = [(time.monotonic(), dict(raw=900, kg=999.0))]

            def close(self):
                pass

            def join(self):
                pass

            def set(self):
                pass

        snap = self.job["snapshot"]
        snap["monotonic_ns"] = time.monotonic_ns()
        mocap = SimpleNamespace(
            error=None,
            worker=Stub(),
            done=Stub(),
            frames=[snap],
            snapshot=lambda names: snap,
            recent=lambda names: snap,
        )
        for mode, fail_at in (("execute", None), ("check", None), ("execute", 5)):
            ctrl = TestController()
            with (
                TemporaryDirectory() as tmp,
                patch("pi_run.open_controller", return_value=ctrl) as factory,
                patch("experiment_runner.auxiliary.Auxiliary", Stub),
            ):
                if snap.get("synthetic"):
                    report = pi_run.run_capture(
                        self.job, mocap, lambda: None, Path(tmp), mode
                    )
                    self.assertEqual(report["status"], "failed")
                    factory.assert_not_called()
                    snap.pop("synthetic")
                report = pi_run.run_capture(
                    self.job,
                    mocap,
                    lambda: "stop" if ctrl.sent == fail_at else None,
                    Path(tmp),
                    mode,
                )
                self.assertTrue(ctrl.stopped)
                self.assertEqual(
                    report["status"],
                    "stopped"
                    if fail_at
                    else "checked"
                    if mode == "check"
                    else "complete",
                    report,
                )
                self.assertTrue((Path(tmp) / "auxiliary.jsonl").is_file())
                if mode == "check":
                    self.assertEqual(ctrl.sent, 0)
                    self.assertFalse((Path(tmp) / "planning.json").exists())
                else:
                    plan = json.loads((Path(tmp) / "planning.json").read_text())
                    self.assertEqual(plan["status"], report["status"])
                    self.assertEqual(len(plan["commands"]), ctrl.sent)
                    logs = (Path(tmp) / "controls.jsonl").read_text().splitlines()
                    for command, line in zip(plan["commands"], logs, strict=True):
                        actual = json.loads(line)
                        self.assertEqual(command, {k: actual[k] for k in command})
                    folders = index(Path(tmp), Path(tmp) / "index")
                    lines = (folders / "alignment.csv").read_text().splitlines()
                    self.assertEqual(len(lines), ctrl.sent + 1)
                    self.assertIn(
                        self.job["trials"][0]["uuid"],
                        (folders / "trials.csv").read_text(),
                    )
                if fail_at:
                    self.assertEqual(ctrl.sent, fail_at)
                    row = json.loads((Path(tmp) / "trials.jsonl").read_text())
                    self.assertEqual(row["status"], "partial")
