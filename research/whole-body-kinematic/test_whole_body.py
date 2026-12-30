"""All physical interfaces are synthetic, including the SSH workers and cameras."""

from copy import deepcopy
from contextlib import contextmanager
import csv
from functools import partial
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import trajectories as tr
import pi_capture
import pose_quality
import presets
import recordings
import server
import twin
from collect_rig import TestController, TestTime
from path_rollout import pack
from pi_run import records
from playback import Halt
from solvers.vfp import COEFFICIENTS


def profile():
    return dict(ticks=[0, 30, 60], values=[
        tr.REST.tolist(), [.5, .1, .2, .3, .1, .2], tr.REST.tolist(),
    ])


class Profiles(unittest.TestCase):
    def test_characterization_catalog(self):
        cases = presets.catalog()
        self.assertEqual(len(cases), 82)
        self.assertEqual(sum(c["group"] == "Figure 2" for c in cases.values()), 26)
        seen = set()
        for name, case in cases.items():
            p = presets.build(case["options"])
            signature = json.dumps([p["ticks"], p["values"]])
            self.assertNotIn(signature, seen, name)
            seen.add(signature)
            rows = np.array(p["values"])
            kind = p["preset"]["kind"]
            if kind == "conditioning":
                self.assertEqual((rows == 2.5).sum(), 30)
            if kind == "order":
                np.testing.assert_equal(rows[3], rows[8])
                self.assertFalse(np.array_equal(rows[2], rows[7]))
            if kind == "rotation":
                self.assertEqual(rows[3].argmax(), tr.MAPPING[0])
                self.assertEqual(rows[6].argmax(), tr.MAPPING[p["preset"]["direction"]])

    def test_calibration_schedule(self):
        for kind, seconds in zip(presets.RUNS, (86, 284, 524, 320, 200, 260), strict=True):
            profile = presets.build(dict(kind=kind))
            self.assertEqual(profile["ticks"][-1], seconds * tr.RATE)
            self.assertEqual(profile["ticks"][1], 12 * tr.RATE)
            self.assertEqual(profile["ticks"][-2], (seconds-20) * tr.RATE)
            first = 4 if kind in ("cycles", "validation") else 1
            self.assertEqual(np.argmax(profile["values"][2]), first)
            job = tr.make_job(profile)
            np.testing.assert_allclose(tr.validate_job(job), tr.table(profile))

    def test_staircase_levels_and_creep(self):
        for motors in ([0], [0, 1]):
            p = presets.build(dict(kind="staircase", motors=motors, peak=2.5, cycles=1, step=.2, dwell=1))
            ends = tr.table(p)[tr.RATE::tr.RATE, :2]
            expected = ([[0, .1], [2.5, .1], [0, .1]] if len(motors) == 1 else
                        [[0, 0], [2.5, 0], [2.5, 2.5], [0, 2.5], [0, 0]])
            np.testing.assert_allclose(ends[::13], expected)
        p = presets.build(dict(kind="long_creep", motors=[5], peak=2.5))
        trace = tr.table(p)[:, 5]
        self.assertEqual(len(trace), 530 * tr.RATE + 1)
        np.testing.assert_allclose(trace[np.array([30, 40, 220, 230, 530])*tr.RATE],
                                   [.1, 2.452, 2.5, .148, .1])

    def test_sweep_respects_profile_limits(self):
        spec = dict(kind="sweep", motors=[0, 5], peak=2, ramp=2)
        p = presets.build(spec)
        self.assertEqual(p["ticks"], [0, 120, 240, 540, 660, 2460])
        for changes in (dict(ramp=.5), dict(peak=2.5), dict(motors=[0, 0])):
            with self.assertRaises(ValueError):
                presets.build(dict(spec, **changes))

    def test_motor_pairs_and_shuffles(self):
        self.assertEqual(tr.PAIRS, [(0, 5), (2, 4), (3, 1)])
        for seed in range(1, 8):
            cap = seed / 2
            rows = tr.shuffle(tr.Coverage(), seed, cap)
            self.assertEqual(len(rows), 8)
            self.assertEqual(len({str(row["profile"]) for row in rows}), 8)
            for row in rows:
                table = tr.table(row["profile"])
                self.assertLessEqual(table.max(), cap)
                np.testing.assert_allclose(table[0], tr.REST)
                np.testing.assert_allclose(table[-1], tr.REST)
                self.assertLessEqual(np.abs(np.diff(table, axis=0)).max() * tr.RATE,
                                     tr.MAX_SLEW + 1e-9)
                for i, j in tr.PAIRS:
                    self.assertLessEqual((table[:, i] + table[:, j]).max(), 4 + 1e-9)

    def test_invalid_shuffle_limits(self):
        for cap in (0, .75, 4, True, None, "1.5"):
            with self.assertRaises(ValueError):
                tr.shuffle(tr.Coverage(), 17, cap)

    def test_coverage_changes_selection(self):
        coverage = tr.Coverage()
        batch = tr.shuffle(coverage, 17)
        cells = tr.features(tr.table(batch[0]["profile"]))
        coverage.add(cells)
        self.assertLessEqual(coverage.score(cells), .5)
        self.assertNotEqual(batch[0]["profile"], tr.shuffle(coverage, 17)[0]["profile"])

    def test_untrusted_edits_and_jobs(self):
        for i, j in tr.PAIRS:
            p = profile()
            p["ticks"] = [0, 180, 360]
            p["values"][1][i] = p["values"][1][j] = 2.01
            with self.assertRaisesRegex(ValueError, "exceeds"):
                tr.table(p)
        for t in [1, -1, 1.5, 61, float("nan")]:
            p = profile()
            p["ticks"][1] = t
            with self.assertRaises(ValueError):
                tr.table(p)
        for value in [np.inf, np.nan, -.1, 3.51]:
            p = profile()
            p["values"][1][0] = value
            with self.assertRaises(ValueError):
                tr.table(p)
        job = tr.make_job(profile())
        for field in ["config", "mapping", "rate", "targets", "schema", "trials"]:
            with self.assertRaises(ValueError):
                tr.validate_job(dict(job, **{field: None}))
        job["targets"][12][2] += .1
        with self.assertRaisesRegex(ValueError, "targets"):
            tr.validate_job(job)


class Simulation(unittest.TestCase):
    def test_partial_rigid_and_centered_marker_rest(self):
        bodies = dict(arm_base=[0, 0, 0, 0, 0, 0, 1],
                      arm_L1=[0, .002, -.061, 0, 0, 0, 1],
                      arm_L3=[0, 0, -1, 0, 0, 0, 1], arm_tip=[0, .03, -.258])
        snap = dict(bodies=bodies, updating=list(bodies))
        rest = twin.fit_rest(snap, {})
        self.assertEqual(set(rest["markers"]), {"arm_L1", "arm_tip"})
        np.testing.assert_allclose(rest["markers"]["arm_tip"], [30, 0, -258], atol=1e-4)
        self.assertGreater(np.linalg.norm(rest["bends"]), 0)
        snap.update(updating=["arm_base"], points_m=[[0, .02, -.26]])
        self.assertEqual(twin.fit_rest(snap, {})["source"], "Markers")
        snap["points_m"].append([0, .01, -.26])
        with self.assertRaises(ValueError):
            twin.fit_rest(snap, {})

    def test_distributed_order_and_rest(self):
        paths = [profile() for _ in range(8)]
        for i, p in enumerate(paths):
            p["values"][1][0] = .2 + i * .05
        bends = np.full((19, 3), .001).tolist()

        def worker(host, request, progress):
            self.assertTrue(request["free_space"])
            self.assertEqual(request["cfg"]["rest_bends"], bends)
            traces = [pack(xyz=np.full((len(t), 20, 3), t[30][0])) for t in request["paths"]]
            return dict(state="same", device_rows={"0": len(traces)}, traces=traces,
                        saved_ticks=0, total_ticks=1, seconds=1)

        with patch.object(twin.twin_compute, "remote", side_effect=worker) as remote:
            result = twin.simulate(paths, "vfp", ["kole", "gulam"], dict(bends=bends))
        self.assertEqual({c.args[0] for c in remote.call_args_list}, {"kole", "gulam"})
        np.testing.assert_allclose([f[0][0][0] for f in result["frames"]],
                                   [p["values"][1][0] for p in paths])

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires provisioned VFP")
    def test_local_newton(self):
        bends = np.zeros((19, 3))
        bends[:, 0] = .006
        result = twin.simulate([profile()], "vfp", [None], dict(bends=bends.tolist()))
        xyz = np.asarray(result["frames"][0])
        self.assertEqual(xyz.shape, (61, 20, 3))
        self.assertGreater(abs(xyz[0, -1, 1]), 1.)
        self.assertGreater(np.ptp(xyz[:, -1, 0]), .2)


class Acquisition(unittest.TestCase):
    def test_gap_labels_and_flanking_poses(self):
        # 20 ms spacing, opposite quaternion signs represent the same orientation.
        times = 10**10 + np.arange(36) * 20_000_000
        poses = np.full((36, 1, 7), np.nan)
        poses[[1, 6, 8, 13, 29, 31], 0] = [0, 0, -.2, 0, 0, 0, 1]
        poses[6, 0, -1] = -1
        poses[8, 0, 0] = .01
        poses[13, 0, 3:] = [0, 0, 1, 0]
        poses[13, 0, 0] = .01
        poses[30, 0] = 0  # invalid quaternion
        report = pose_quality.summarize(["arm_tip"], times, poses, times[0])
        tip = report["bodies"]["arm_tip"]
        self.assertEqual(tip["missing"], 30)
        self.assertAlmostEqual(tip["percent"], 100 * 30/36)
        self.assertEqual([g["label"] for g in tip["intervals"]],
                         ["lost", "fixable", "uncertain", "uncertain", "lost", "fixable", "lost"])
        self.assertEqual(tip["intervals"][1],
                         dict(label="fixable", first=2, last=5, start_s=.04, last_s=.1))
        self.assertEqual(pose_quality.classify(300, poses[1, 0], poses[6, 0]), "uncertain")

    def test_no_commands_has_no_missing_percentage(self):
        with TemporaryDirectory() as tmp:
            quality = recordings.aligned(Path(tmp))["poseQuality"]
            self.assertIsNone(quality["origin_monotonic_ns"])
            self.assertIsNone(quality["aligned"]["bodies"]["arm_tip"]["percent"])
            json.dumps(quality, allow_nan=False)

    def test_mocap_dropouts_do_not_interrupt_recording(self):
        job = tr.make_job(profile())
        clock = TestTime()
        mocap = Mock(frames=[], clouds=[], error=None, done=threading.Event())
        pose = [0, 0, -.2, 0, 0, 0, 1]

        class DropoutController(TestController):
            def command(self, targets, **kwargs):
                assert not gc.isenabled()
                super().command(targets, **kwargs)
                if self.sent >= 45:
                    mocap.error = "Mocap disconnected"
                    return
                if 20 <= self.sent < 32:
                    return
                bodies = dict.fromkeys(recordings.BODIES, pose)
                if 8 <= self.sent < 16:
                    del bodies["arm_tip"]
                mocap.frames.append(dict(monotonic_ns=clock.monotonic_ns(), bodies=bodies))

        ctrl = DropoutController()
        player = partial(pi_capture.FreePlayback, clock=clock)
        with TemporaryDirectory() as tmp, patch.object(pi_capture, "FreePlayback", player):
            folder = Path(tmp)
            before = gc.isenabled()
            report = pi_capture.execute(job, folder, mocap, lambda: None, lambda _: ctrl, None)
            self.assertEqual(gc.isenabled(), before)
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["mocap_error"], "Mocap disconnected")
            quality = recordings.aligned(folder)["poseQuality"]
            raw, aligned = quality["mocap"], quality["aligned"]
            self.assertEqual(raw["bodies"]["arm_tip"]["missing"], 8)
            self.assertEqual(raw["bodies"]["arm_base"]["missing"], 0)
            self.assertEqual(raw["bodies"]["arm_tip"]["intervals"][0]["label"], "uncertain")
            self.assertEqual(aligned["frames"], 61)
            self.assertEqual(aligned["bodies"]["arm_base"]["intervals"][-1]["label"], "lost")
            self.assertEqual(quality["origin_monotonic_ns"], next(
                row["monotonic_ns"] for row in recordings.read(folder / "controls.jsonl")
                if row["sample"] is not None))
            with np.load(folder / "samples.npz") as data:
                self.assertEqual(len(data["sample"]), ctrl.sent)
                moving = np.isfinite(data["sample"])
                self.assertEqual(data["sample"][moving][-1], len(job["targets"]) - 1)
                np.testing.assert_allclose(data["target_kgf"][moving], job["targets"], atol=1e-6)
                poses = data["world_m_xyzw"]
                self.assertTrue(np.isnan(poses[10, recordings.BODIES.index("arm_tip")]).all())
                np.testing.assert_allclose(poses[10, 0], pose)
                self.assertTrue(np.isnan(poses[25]).all())
                self.assertTrue(np.isfinite(poses[35]).all())
                self.assertTrue(np.isnan(poses[50:]).all())

    def test_low_load_only_accepted_after_release(self):
        ctrl = TestController()
        play = pi_capture.FreePlayback(tr.make_job(profile()), ctrl, None,
                                       lambda: None, TestTime())
        ctrl.loads[-1] = -0.02
        self.assertFalse(play.loads_settled(ctrl.loads))
        with patch.object(ctrl, "command"):
            self.assertTrue(play.settle())
        self.assertEqual(play.log[-1]["measured_kgf"][-1], -0.02)
        ctrl.loads[0] = 0.14
        self.assertFalse(play.loads_settled(ctrl.loads))
        status = ctrl.status()
        status[0] = (np.nan, 0, 0)
        with patch.object(ctrl, "status", return_value=status), self.assertRaises(Halt):
            play.check()

    def test_slow_settling_after_release(self):
        self.assertEqual(pi_capture.Playback.settle_timeout_s, 15)
        clock = TestTime()
        play = pi_capture.FreePlayback(tr.make_job(profile()), TestController(), None,
                                       lambda: None, clock)
        start = clock.monotonic_ns()
        play.stable = lambda: clock.monotonic_ns() - start >= 20_000_000_000
        self.assertTrue(play.settle())
        play.stable = lambda: False
        start = clock.monotonic_ns()
        with self.assertRaisesRegex(Halt, "after release"):
            play.settle()
        self.assertAlmostEqual((clock.monotonic_ns() - start) / 1e9, 25, delta=.02)

    def test_open_loop_and_stop(self):
        for action, expected in [(None, "complete"), ("release", "released"), ("stop", None)]:
            job = tr.make_job(profile())
            ctrl = TestController()
            play = pi_capture.FreePlayback(job, ctrl, None, lambda: action if ctrl.sent > 12 else None,
                                           TestTime())
            if expected:
                self.assertEqual(play.execute(), expected)
                np.testing.assert_allclose(play.log[-1]["target_kgf"], tr.REST)
            else:
                with self.assertRaises(Halt):
                    play.execute()
                self.assertEqual(ctrl.sent, 13)
            self.assertTrue(ctrl.stopped)
            self.assertIn("measured_kgf", play.log[0])
            self.assertIn("motor_steps", play.log[0])

    def test_pose_alignment_gaps(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            controls = [dict(sample=i, monotonic_ns=stamp, target_kgf=[.1]*6,
                             measured_kgf=[.09]*6, motor_steps=[i]*6)
                        for i, stamp in enumerate((10**9, 2*10**9))]
            pose = [0, 0, -.2, 0, 0, 0, 1]
            records(folder / "controls.jsonl", controls)
            records(folder / "mocap.jsonl", [dict(monotonic_ns=10**9+1000000,
                                                  bodies={k: pose for k in recordings.BODIES})])
            result = recordings.aligned(folder)
            self.assertEqual(result["poses"], dict.fromkeys(recordings.BODIES, 1))
            with np.load(folder / "samples.npz") as data:
                np.testing.assert_allclose(data["world_m_xyzw"][0, 1], pose)
                self.assertTrue(np.isnan(data["world_m_xyzw"][1]).all())
                self.assertEqual(data["pose_minus_command_ms"][0], 1)

    def test_external_picker_disconnect_and_reset(self):
        with TemporaryDirectory() as tmp:
            default = Path(tmp) / "data" / "study"
            external = Path(tmp) / "External SSD"
            external.mkdir()
            with patch.object(recordings, "DATA", default), patch.object(server, "DATA", default):
                studio = server.Studio(default)
                chosen = Mock(returncode=0, stdout=str(external) + "/\n")
                with patch.object(recordings.subprocess, "run", return_value=chosen):
                    result = studio.dispatch("/workspace", {})
                self.assertEqual(result["workspace"], str(external.resolve()))
                external.rename(Path(tmp) / "disconnected")
                with self.assertRaisesRegex(ValueError, "disconnected"):
                    recordings.collect(studio.work, tr.make_job(profile()), False, Mock())
                self.assertFalse(external.exists())
                result = studio.dispatch("/workspace", dict(reset=True))
                self.assertEqual(result["workspace"], str(default.resolve()))
                with self.assertRaisesRegex(ValueError, "archives"):
                    recordings.workspace(default.parent / "archives")

    def test_failed_encode_retains_capture(self):
        with TemporaryDirectory() as tmp:
            session = Path(tmp) / "recordings" / "trial"
            folder = session / "video"
            folder.mkdir(parents=True)
            camera = folder / "cam"
            camera.mkdir()
            clip = camera / "clip-1.mp4"
            clip.write_bytes(b"raw")
            sidecar = camera / "clip-1.json"
            pi_capture.dump(sidecar, dict(camera="cam", takeId="T", file="cam/clip-1.mp4"))
            status = dict(cameras=[dict(id="cam", recording=False)])
            takes = {"cam": dict(takeId="T")}
            queue = recordings.video_queue
            with patch.object(recordings.xrkinescope, "request", return_value=status):
                recordings.finalize_video(folder, takes)
            pi_capture.dump(session / "session.json", dict(session="trial", takes=takes))
            with patch.object(queue, "encode", side_effect=ValueError("Timing changed")):
                queue.enqueue(session).result(timeout=2)
            self.assertEqual((folder / "cam_clip-1.mp4").read_bytes(), b"raw")
            saved = json.loads((session / "session.json").read_text())
            self.assertEqual(saved["encoding"], "failed")
            self.assertEqual(saved["takes"]["cam"]["encodingError"], "Timing changed")

    def test_camera_recording_archive_and_coverage_of_stopped_trial(self):
        job = tr.make_job(profile(), fit="vfp")
        with TemporaryDirectory() as tmp, patch.object(recordings, "DATA", Path(tmp)/"data"/"study"):
            drive = Path(tmp) / "External SSD"
            drive.mkdir()
            work = recordings.workspace(drive)
            key = "whole-" + job["session"]
            archive = Path(tmp) / "archives" / key
            archive.mkdir(parents=True)
            cameras = dict(cameras=[dict(id="cam", recording=False)])
            mocap = Mock(frames=[], clouds=[], error="No stream", done=threading.Event())
            ctrl = TestController()

            def exchange(mode, request, operator, endpoint):
                self.assertEqual(mode, "execute")
                self.assertIn("pi_capture.py execute", endpoint[-1])
                self.assertIn("cam", request["xr_takes"])
                camera = next((work / "recordings").glob("*/video")) / "cam"
                camera.mkdir()
                (camera / "clip-1.mp4").write_bytes(b"original")
                pi_capture.dump(camera / "clip-1.json", dict(camera="cam", takeId="T",
                                                           file="cam/clip-1.mp4", frames=[42]))
                return pi_capture.execute(request, archive, mocap,
                                          lambda: "stop" if ctrl.sent > 12 else None,
                                          lambda _: ctrl, None)

            started, resume = threading.Event(), threading.Event()

            def encode(clip, dest):
                started.set()
                if not resume.wait(3):
                    raise RuntimeError("Recorder blocked on compression")
                dest.write_bytes(b"compressed")
                return 7_990_000

            queue = recordings.video_queue
            with patch.object(queue, "encode", side_effect=encode), \
                    patch.object(recordings.shutil, "which", return_value="/test"), \
                    patch.object(recordings.xrkinescope, "request", side_effect=[
                cameras, cameras, dict(changed=True, serverDate=42, customDestination=True),
                dict(cameras=[dict(id="cam", recording=True, takeId="T")]),
                dict(takeId="T"), dict(changed=True),
                dict(cameras=[dict(id="cam", recording=False, saving=True)]), cameras,
            ]), patch.object(recordings.collect_rig, "exchange", side_effect=exchange), \
                    patch.object(recordings.archive_staging, "archive", return_value=archive.parent) as save:
                result = recordings.collect(work, job, True, lambda *_: b".")
                self.assertTrue(started.wait(1))
                self.assertEqual(result["encoding"], "pending")
                self.assertEqual(queue.progress()["pending"], 1)
                resume.set()
                queue.worker.submit(lambda: None).result(timeout=2)
                self.assertEqual(queue.progress()["pending"], 0)
            self.assertFalse((work / "recordings" / result["name"] / "prediction.npz").exists())
            save.assert_called_once_with(key)
            self.assertEqual(result["status"], "stopped")
            self.assertEqual(result["samples"], 13)
            self.assertTrue(ctrl.stopped)
            self.assertEqual(result["mocapError"], "No stream")
            entry = json.loads((work / "experiment_log.jsonl").read_text())
            self.assertEqual(entry["status"], "stopped")
            self.assertEqual(entry["takes"]["cam"]["takeId"], "T")
            session = work / entry["recording"]
            self.assertFalse((session / "video/cam").exists())
            self.assertEqual((session / entry["takes"]["cam"]["file"]).read_bytes(), b"compressed")
            self.assertEqual(entry["takes"]["cam"]["encoding"], "pending")
            event = json.loads((work / "video_encoding.jsonl").read_text())
            self.assertEqual(event["takes"]["cam"]["saved_bps"], 7_990_000)
            metadata = json.loads((session / "video/cam_clip-1.json").read_text())
            self.assertEqual(metadata["file"], "cam_clip-1.mp4")
            self.assertEqual(metadata["frames"], [42])
            self.assertEqual(entry["arm_tip_aligned_missing_pct"], 100)
            self.assertEqual(entry["arm_tip_lost"], 1)
            history, info = recordings.history(work)
            self.assertEqual(len(info["recordings"]), 1)
            saved = info["recordings"][0]["poseQuality"]
            self.assertEqual(saved, result["poseQuality"])
            self.assertEqual(saved["mocap"]["frames"], 0)
            for body in saved["aligned"]["bodies"].values():
                self.assertEqual(body["percent"], 100)
                self.assertEqual(body["intervals"][0]["label"], "lost")
            actual = [row["target_kgf"] for row in recordings.read(archive / "controls.jsonl")]
            self.assertEqual(set(history.counts[0]), tr.features(actual)[0])
            self.assertLess(len(history.counts[0]), len(tr.features(job["targets"])[0]))

    def test_offline_and_stale_deployments(self):
        with TemporaryDirectory() as tmp, patch.object(recordings, "DATA", Path(tmp)/"study"):
            studio = server.Studio(recordings.DATA)
            payload = dict(revision=studio.revision, profile=profile(), fit="vfp", video=False)
            with self.assertRaisesRegex(ValueError, "Offline"):
                studio.dispatch("/deploy", payload)
            studio.live = True
            studio.reset()
            with self.assertRaisesRegex(ValueError, "rest changed"):
                studio.dispatch("/deploy", payload)
            run = server.Run(tr.make_job(deepcopy(profile())))
            run.last -= 3
            run.poll("/poll")
            run.poll("/release")
            self.assertEqual(run.heartbeat("approach", 1.), b"x")

    def test_link_loss_recovers_closed_data_without_reissuing_commands(self):
        job = tr.make_job(profile(), fit="vfp")
        key = "whole-" + job["session"]
        with TemporaryDirectory() as tmp, patch.object(recordings, "DATA", Path(tmp)/"study"):
            work = recordings.workspace(recordings.DATA)
            archive = Path(tmp) / "archives" / key
            archive.mkdir(parents=True)
            pi_capture.dump(archive / "summary.json", dict(status="stopped", session=job["session"]))
            with patch.object(recordings.collect_rig, "exchange", side_effect=RuntimeError("Lost SSH")) as run, \
                    patch.object(recordings.archive_staging, "archive", return_value=archive.parent):
                result = recordings.collect(work, job, False, lambda *_: b".")
            run.assert_called_once()
            self.assertEqual(result["status"], "stopped")
            self.assertEqual(result["error"], "Lost SSH")
            self.assertEqual(result["archive"], str(archive))

    def test_motive_labels_survive_missing_base_and_stream_loss(self):
        with TemporaryDirectory() as tmp, patch.object(recordings, "DATA", Path(tmp)/"study"):
            studio = server.Studio(recordings.DATA, live=True)
            snap = dict(bodies={"arm_L1": [0]*7, "arm_tip": [0]*7}, updating=["arm_L1"])
            with patch.object(recordings, "snapshot", side_effect=[snap, RuntimeError("Offline")]):
                result = studio.dispatch("/rest", {})
                self.assertEqual(result["rest"]["source"], "Nominal")
                self.assertEqual(result["bodies"], dict(arm_base="Missing", arm_L1="Updating",
                                                        arm_L2="Missing", arm_L3="Missing", arm_tip="Frozen"))
                self.assertEqual(set(studio.dispatch("/rest", {})["bodies"].values()), {"Unavailable"})

    def test_reviewed_motion_survives_simulation_and_transport(self):
        with TemporaryDirectory() as tmp, patch.object(recordings, "DATA", Path(tmp)/"study"):
            studio = server.Studio(recordings.DATA, live=True)
            p = profile()
            payload = dict(revision=studio.revision, fit="vfp", video=False)
            frames = [[[0, 0, 0]] * 20] * 61
            with patch.object(twin, "simulate", return_value=dict(frames=[frames])):
                preview = studio.dispatch("/simulate", dict(payload, profiles=[p], hosts=[None]))
                self.assertEqual(preview["frames"], [frames])
            ready, finish = threading.Event(), threading.Event()

            def run(work, job, video, heartbeat):
                ready.set()
                finish.wait(2)
                return {"status": "complete"}

            with patch.object(recordings, "collect", side_effect=run) as collect:
                result = studio.dispatch("/deploy", dict(payload, profile=p))
                self.assertTrue(ready.wait(1))
                try:
                    _, job, video, heartbeat = collect.call_args.args
                    self.assertFalse(video)
                    np.testing.assert_array_equal(tr.validate_job(json.loads(json.dumps(job))), tr.table(p))
                    with self.assertRaisesRegex(ValueError, "in progress"):
                        studio.dispatch("/deploy", dict(payload, profile=p))
                    studio.dispatch("/stop", result)
                    self.assertEqual(heartbeat("approach", .5), b"x")
                finally:
                    finish.set()
                    studio.pool.shutdown()


class Batch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.studio = server.Studio(self.root, live=True)
        self.addCleanup(self.studio.pool.shutdown)
        self.payload = dict(revision=self.studio.revision, fit="vfp", counts=[1,1,0,0,0,0,0],
                            video=False, notes="synthetic, batch")

    def finish(self, request):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            response = self.studio.dispatch("/poll", request)
            if response.get("done"):
                return response
            time.sleep(.01)
        self.fail("Synthetic collection did not finish")

    def test_preset_batch_matches_previews(self):
        cases = list(self.studio.cases)[8:10]
        payload = dict(self.payload, cases=cases)
        with self.assertRaises(ValueError):
            self.studio.dispatch("/batch", payload)
        del payload["counts"]
        for bad in ([], ["missing"], cases * 2):
            with self.assertRaises(ValueError):
                self.studio.dispatch("/batch", dict(payload, cases=bad))
        previews = [self.studio.dispatch("/preset", dict(payload, options=dict(kind=k))) for k in cases]
        with patch.object(recordings, "collect", return_value=dict(status="complete")) as collect:
            done = self.finish(self.studio.dispatch("/batch", payload))
        self.assertEqual(done["batch"]["completed"], 2)
        self.assertEqual([call.args[1]["profile"] for call in collect.call_args_list], previews)
        with patch.object(recordings, "collect", return_value=dict(status="complete", videoIssues=["camera"])) as collect:
            self.finish(self.studio.dispatch("/batch", payload))
            self.assertEqual(collect.call_count, 1)

    def test_manual_and_batch_share_logs(self):
        archive = self.root / "archives"

        def exchange(mode, job, operator, endpoint):
            folder = archive / ("whole-" + job["session"])
            folder.mkdir(parents=True)
            mocap = Mock(frames=[], clouds=[], error="No stream", done=threading.Event())
            return pi_capture.execute(job, folder, mocap, lambda: None, lambda _: TestController(), None)

        with patch.object(recordings.collect_rig, "exchange", side_effect=exchange), \
                patch.object(recordings.archive_staging, "archive", return_value=archive), \
                patch.object(pi_capture, "FreePlayback", partial(pi_capture.FreePlayback, clock=TestTime())):
            manual = self.finish(self.studio.dispatch("/deploy", dict(self.payload, profile=profile())))
            self.assertEqual(manual["result"]["status"], "complete")
            done = self.finish(self.studio.dispatch("/batch", self.payload))
            self.assertNotIn("error", done)
            self.assertEqual(done["batch"]["completed"], 2)
            self.assertGreater(done["batch"]["recorded_s"], 0)
        log = list(recordings.read(self.root / "experiment_log.jsonl"))
        self.assertEqual([r["max_tendon_kgf"] for r in log], [None, .5, 1])
        self.assertEqual([r["trial"] for r in log], [None, 1, 2])
        self.assertEqual(log[1]["batch"], log[2]["batch"])
        with (self.root / "experiment_log.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["session"] for r in rows], [r["session"] for r in log])
        self.assertEqual(rows[1]["notes"], self.payload["notes"])

    def test_next_camera_recording_while_first_encode_is_blocked(self):
        queue = recordings.video_queue
        started, release = threading.Event(), threading.Event()
        archive = self.root / "archive"
        recorded = []

        @contextmanager
        def record(job, folder):
            job["xr_takes"] = {"cam": dict(takeId=job["session"])}
            camera = folder / "cam"
            camera.mkdir()
            (camera / "clip-1.mp4").write_bytes(b"capture")
            pi_capture.dump(camera / "clip-1.json", dict(camera="cam", takeId=job["session"],
                                                        file="cam/clip-1.mp4"))
            yield []

        def exchange(mode, job, operator, endpoint):
            if recorded:
                self.assertTrue(started.wait(1))
                self.assertFalse(release.is_set())
            recorded.append(job["session"])
            folder = archive / ("whole-" + job["session"])
            folder.mkdir(parents=True)
            frames = Mock(frames=[], clouds=[], error=None, done=threading.Event())
            return pi_capture.execute(job, folder, frames, lambda: None, lambda _: TestController(), None)

        def encode(clip, dest):
            started.set()
            self.assertTrue(release.wait(6))
            self.assertEqual(clip.read_bytes(), b"capture")
            return 8_000_000

        with patch.object(recordings.shutil, "which", return_value="/test"), \
                patch.object(recordings.xrkinescope, "record", record), \
                patch.object(recordings.xrkinescope, "request", return_value=dict(
                    cameras=[dict(id="cam", recording=False)])), \
                patch.object(recordings.collect_rig, "exchange", exchange), \
                patch.object(recordings.archive_staging, "archive", return_value=archive), \
                patch.object(pi_capture, "FreePlayback", partial(pi_capture.FreePlayback, clock=TestTime())), \
                patch.object(queue, "encode", side_effect=encode):
            try:
                done = self.finish(self.studio.dispatch("/batch", dict(self.payload, video=True)))
                self.assertEqual(done["batch"]["completed"], 2)
                self.assertEqual(queue.progress()["pending"], 2)
            finally:
                release.set()
                queue.worker.submit(lambda: None).result(timeout=3)
        events = list(recordings.read(self.root / "video_encoding.jsonl"))
        self.assertEqual([e["session"] for e in events], recorded)
        self.assertEqual([e["encoding"] for e in events], ["completed", "completed"])

    def test_camera_failure_logs_and_ends_batch(self):
        with patch.object(recordings.xrkinescope, "available", side_effect=ValueError("No camera")), \
                patch.object(recordings.collect_rig, "exchange") as exchange:
            done = self.finish(self.studio.dispatch("/batch", dict(self.payload, video=True)))
        exchange.assert_not_called()
        self.assertEqual(done["batch"]["completed"], 0)
        self.assertIn("No camera", done["error"])
        entry = json.loads((self.root / "experiment_log.jsonl").read_text())
        self.assertEqual(entry["status"], "failed")

    def test_stop_and_release_between_trials(self):
        for command in ("/stop", "/release"):
            started, resume = threading.Event(), threading.Event()

            def collect(work, job, video, heartbeat):
                started.set()
                resume.wait(2)
                return dict(status="complete", name="fake")

            with patch.object(recordings, "collect", side_effect=collect) as attempts:
                request = self.studio.dispatch("/batch", self.payload)
                self.assertTrue(started.wait(2))
                self.studio.dispatch(command, request)
                resume.set()
                done = self.finish(request)
                self.assertNotIn("error", done)
                self.assertEqual(attempts.call_count, 1)

    def test_invalid_batch(self):
        for counts in ([], [0]*7, [True]*7, [-1]*7, [1.2]*7, [1000]*7):
            with self.assertRaises(ValueError):
                self.studio.dispatch("/batch", dict(self.payload, counts=counts))
        self.studio.live = False
        with self.assertRaisesRegex(ValueError, "Offline"):
            self.studio.dispatch("/batch", self.payload)


if __name__ == "__main__":
    unittest.main()
