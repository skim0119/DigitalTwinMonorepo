"""Deterministic checks of guided planning without rig access or Newton setup."""
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import planning
import posture
import waypoints as wp
from path_rollout import HZ, command_table
from planner_web import Planner
from policy import NEWTONS_PER_KGF
from twin_compute import _schedule


def point(final=True):
    return dict(motor=[.1, .2, .3, .4, .5, .6], seconds=.5,
                xyz=np.zeros((20, 3)).tolist(), final=final)


class GuidedTest(unittest.TestCase):
    def test_cancel_plan_discards_finished_batch_and_allows_retry(self):
        planner = Planner(SimpleNamespace(live=False), None)
        planner.revision, planner.custom = "scene", True
        planner.cfg = dict(cylinder="arm_cyl_r20", length_mm=180)
        planner.geom = {}
        request = dict(revision="scene", planner="pathway", algorithm="rrt_cem",
                       goals=[[1, 0, 90]], speed=1, rounds=1, search_id="old")

        def solve(cfg, geom, server, progress, algorithm, *, checkpoint, preview):
            progress("First batch")
            preview(dict(label="RRT seeds"))
            self.assertEqual(planner.dispatch("/progress", {})["preview"]["label"], "RRT seeds")
            planner.dispatch("/plan", dict(cancel_search="old"))
            checkpoint()
            self.fail("Cancelled search started another batch")

        with patch.object(planning, "plan", side_effect=solve):
            self.assertEqual(planner.dispatch("/plan", request), dict(cancelled=True))
        self.assertIsNone(planner.simulation)
        self.assertIsNone(planner.dispatch("/progress", {})["preview"])
        self.assertFalse(planner.lock.locked())
        with patch.object(planning, "plan", return_value=dict(trials=[])) as retry:
            self.assertTrue(planner.dispatch("/plan", request)["cancelled"])
            self.assertIn("plan_id", planner.dispatch("/plan", dict(request, search_id="new")))
            retry.assert_called_once()

    def test_cancel_grasp_during_batch(self):
        planner = Planner(SimpleNamespace(live=False), None)
        planner.revision, planner.custom = "scene", True
        planner.cfg = dict(cylinder="arm_cyl_r20", length_mm=180)
        planner.geom = dict(center_mm=[0, -56, -110], axis=[0, 0, 1])
        request = dict(revision="scene", planner="pathway", algorithm="guided_cem",
                       goals=[[1, 0, 90]], waypoint_goal=True, grasp_id="old")
        entered, finish = Event(), Event()

        def batch(*args, **kwargs):
            entered.set()
            self.assertTrue(finish.wait(5))
            return dict(reports=[])

        with patch.object(planning, "Search"), patch("twin_compute.compute", side_effect=batch) as run:
            with ThreadPoolExecutor(max_workers=1) as pool:
                old = pool.submit(planner.dispatch, "/plan", request)
                self.assertTrue(entered.wait(5))
                planner.dispatch("/plan", dict(cancel_grasp="old"))
                self.assertFalse(old.done())
                finish.set()
                self.assertEqual(old.result(timeout=5), dict(cancelled=True))
            self.assertEqual(run.call_count, 1)
            self.assertFalse(run.call_args.kwargs["final"])
        with patch.object(planning, "compute_grasp", return_value="new result") as solve:
            self.assertEqual(planner.dispatch("/plan", request), dict(cancelled=True))
            self.assertEqual(planner.dispatch("/plan", dict(request, grasp_id="new")), "new result")
            solve.assert_called_once()

    def test_cancel_drains_active_hosts_without_scheduling_more(self):
        started, finished = Barrier(2, timeout=5), Event()
        completed = []

        def run(host, job):
            started.wait()
            finished.set()
            completed.append(job)
            return {}

        def checkpoint():
            if finished.is_set():
                raise CancelledError()

        with self.assertRaises(CancelledError):
            _schedule(["a", "b"], list(range(8)), run, lambda _: None, checkpoint=checkpoint)
        self.assertCountEqual(completed, [0, 1])

    def test_background_grasp_allows_preview_and_isolates_scene(self):
        planner = Planner(SimpleNamespace(live=False), None)
        planner.revision = "scene"
        planner.custom = True
        planner.cfg, planner.geom = {}, {"axis": [1, 0, 0]}
        request = dict(revision="scene", planner="pathway", algorithm="guided_cem",
                       goals=[[1, 0, 90]], waypoint_goal=True)

        def solve(cfg, geom, server, progress, goal, *, checkpoint):
            self.assertFalse(planner.lock.locked())
            planner.geom["axis"][0] = 0
            self.assertEqual(geom["axis"][0], 1)
            with patch.object(planning, "preview_waypoint", return_value="preview"):
                self.assertEqual(planner.dispatch("/plan", dict(request, waypoint_goal=False,
                                 preview_waypoint=True, speed=1.)), "preview")
            return "solved"

        with patch("rig.check_goal"), patch.object(planning, "compute_grasp", side_effect=solve):
            self.assertEqual(planner.dispatch("/plan", request), "solved")
            with self.assertRaisesRegex(ValueError, "Setup changed"):
                planner.dispatch("/plan", dict(request, revision="old"))

    def setUp(self):
        self.study = SimpleNamespace(cfg=dict(speed=1.), start=np.zeros((20, 3)))

    def test_unset_measured_limits(self):
        cfg = dict(target_limit_kgf=None, slew_kgf_s=None)
        self.assertEqual(wp.limits(cfg), wp.rig.POINT_TARGET)
        self.assertEqual(cfg["slew_kgf_s"], wp.rig.POINT_SLEW)
        cfg.update(target_limit_kgf=.5, slew_kgf_s=.25)
        self.assertEqual(wp.limits(cfg), .5)
        self.assertEqual(cfg["slew_kgf_s"], .25)

    def test_geometry_tracks_controls_without_dynamics(self):
        cfg = dict(cylinder="arm_cyl_r20", length_mm=180)
        geom = dict(center_mm=[0, -56, -110], axis=[0, 0, 1])
        with patch.object(posture, "Arm", side_effect=AssertionError("Dynamics in preview")):
            poses = [wp.ideal_posture(cfg, geom, goal) for goal in
                     ([1, 0, 90], [-1, 0, 90], [1, 12, 90], [1, 0, 65])]
        xyz = np.array(poses[0]["xyz"])
        for pose in poses:
            links = np.diff(pose["xyz"], axis=0, prepend=[[0., 0., 0.]])
            np.testing.assert_allclose(np.linalg.norm(links, axis=1), posture.L)
        for pose in poses[1:]:
            self.assertGreater(wp.pathway.rms(xyz, pose["xyz"]), 1.)
        seeds = list(wp.tension_seeds(posture.scene(cfg, geom), poses[0], posture.MAXIMUM))
        self.assertEqual(len(seeds), 18)
        for i in range(6):
            np.testing.assert_allclose(seeds[i], np.roll(seeds[0], i))

    def test_fixed_shape_search(self):
        cfg = dict(cylinder="arm_cyl_r20", length_mm=180)
        geom = dict(center_mm=[0, -56, -110], axis=[0, 0, 1])
        goal = [1, 0, 90]
        ideal = wp.ideal_posture(cfg, geom, goal)
        checks = []

        def evaluate(host, operation, cfg, geom, workers, progress, **args):
            self.assertEqual(operation, "posture_rows")
            checks.append(args["final"])
            runs = []
            for i, (q, _) in enumerate(args["rows"]):
                self.assertEqual(q, ideal["q"])
                pose = np.array(ideal["xyz"])/1000
                pose[:, 0] += .001*(len(args["rows"])-i)
                report = dict(axial_mm=0., angle_deg=90., turn=200., links=5,
                              drift_mm=1., overlap_mm=0., nonlocal_gap_mm=2., admissible=True)
                runs.append((report, pose))
            return dict(reports=runs)

        with patch("twin_compute.compute", side_effect=evaluate):
            best = wp.optimize_hold(cfg, geom, None, lambda _: None, goal, ideal)
        self.assertEqual(checks, [False, False, False, True])
        self.assertAlmostEqual(best["rms"], 1.)

    def test_computed_endpoints(self):
        self.study.run = lambda *_: None
        self.study.progress = lambda _: None
        ref = dict(force_n=np.arange(6)*.1*NEWTONS_PER_KGF,
                   pose=np.full((20, 7), .03), held=False, rms=5.,
                   report=dict(axial_mm=1., angle_deg=80.))
        cfg = dict(length_mm=180, cylinder="arm_cyl_r20")
        geom = dict(center_mm=[0, -56, -110], axis=[0, 0, 1])
        with patch.object(planning, "Search", return_value=self.study), patch.object(
                wp, "optimize_hold", return_value=ref) as solve:
            with self.assertRaises(ValueError):
                planning.compute_grasp(cfg, {}, None, None, [0, 0, 90])
            result = planning.compute_grasp(cfg, geom, None, None, [-1, 12, 80])
            self.assertEqual(solve.call_args.args[4], [-1, 12, 80])
            self.assertEqual(result["goal"]["ideal"], solve.call_args.args[5]["xyz"])
            self.assertFalse(result["goal"]["matched"])
            rows, targets = wp.decode([result["goal"]], self.study)
            np.testing.assert_allclose(rows[0, :6], np.arange(6)*.1)
            np.testing.assert_allclose(targets[0], 30.)
            self.assertFalse(result["goal"]["held"])

    def test_guided_route_keeps_goal(self):
        goal = [-1, 12, 75]
        cfg = dict(length_mm=180, goals=[goal], waypoints=[point()])
        with patch.object(planning, "Search") as study, patch("guided_cem.search") as run:
            planning.plan(cfg, {}, None, None, "guided_cem")
            self.assertEqual(study.call_args.args[3:5], (-1, goal))
            run.assert_called_once_with(study.return_value, cfg["waypoints"])

    def test_order_and_bounds(self):
        rows, _ = wp.decode([point(False), point()], self.study)
        np.testing.assert_allclose(command_table(rows)[0][-1], point()["motor"], atol=.005)
        for invalid in ([], [point(False)], [point(), point()], [point()]*7,
                        [dict(point(), xyz=[[0]*3]*19)],
                        [dict(point(), motor=[-1]*6)], [dict(point(), motor=[np.nan]*6)],
                        [dict(point(), seconds=-1)], [dict(point(), motor=[9]*6)]):
            with self.assertRaises(ValueError):
                wp.decode(invalid, self.study)

    def test_preview_uses_the_whole_prefix(self):
        with patch.object(planning, "Search", return_value=self.study), patch.object(
                wp.rrt, "reachable", return_value=None):
            def run(label, paths):
                path, = paths
                self.assertEqual(path.shape, (3, 7))
                self.assertEqual(path[-1, -1], 8.)
                return [dict(xyz=np.zeros((1, 20, 3)), turn=np.zeros(2*HZ))]
            self.study.run = run
            result = planning.preview_waypoint(self.study.cfg, {}, None, None, [point(False), point()], True)
            self.assertFalse(result["clear"])
            self.assertEqual(result["elapsed"], 2)

    def test_identical_postures_have_zero_projection_variance(self):
        nodes = [dict(xyz=point()["xyz"], motor=point()["motor"])] * 2
        self.assertEqual(wp.projections(nodes)["xyz"]["variance"], [0., 0.])

    def test_guided_release_never_expands_on_miss(self):
        study = SimpleNamespace(vertical=True, waypoint_targets=[point()], timed=lambda path: path)
        first = dict(path_ok=True)
        calls = []

        def evaluate(paths, *, release_knot):
            self.assertEqual(release_knot, 2)
            calls.append(len(paths))
            return first

        study.evaluate = evaluate
        path = np.ones((2, 7))
        planning.Search.release(study, path)
        self.assertEqual(calls, [1])
        first.update(path_ok=False, prediction=dict(wrapped=True))
        planning.Search.release(study, path)
        self.assertEqual(calls, [1, 1])
