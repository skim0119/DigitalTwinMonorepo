"""Deterministic checks of guided planning without rig access or Newton setup."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import pathway_web
import waypoints as wp
from path_rollout import HZ, command_table


def point(final=True):
    return dict(motor=[.1, .2, .3, .4, .5, .6], seconds=.5,
                xyz=np.zeros((20, 3)).tolist(), final=final)


class GuidedTest(unittest.TestCase):
    def test_cancel_grasp_during_batch(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from planner_web import Planner
        planner = Planner(SimpleNamespace(live=False), None)
        planner.revision, planner.custom = "scene", True
        planner.cfg = dict(cylinder="arm_cyl_r20", length_mm=180)
        planner.geom = dict(center_mm=[0, -56, -110], axis=[0, 0, 1])
        request = dict(revision="scene", planner="pathway", algorithm="waypoints",
                       goals=[[1, 0, 90]], waypoint_goal=True, grasp_id="old")
        entered, finish = Event(), Event()

        def batch(*args, **kwargs):
            entered.set()
            self.assertTrue(finish.wait(5))
            return dict(reports=[])

        with patch.object(pathway_web, "Search"), patch("twin_compute.compute", side_effect=batch) as run:
            with ThreadPoolExecutor(max_workers=1) as pool:
                old = pool.submit(planner.dispatch, "/plan", request)
                self.assertTrue(entered.wait(5))
                planner.dispatch("/plan", dict(cancel_grasp="old"))
                self.assertFalse(old.done())
                finish.set()
                self.assertEqual(old.result(timeout=5), dict(cancelled=True))
            self.assertEqual(run.call_count, 1)
            self.assertFalse(run.call_args.kwargs["final"])
        with patch.object(wp, "endpoints", return_value="new result") as solve:
            self.assertEqual(planner.dispatch("/plan", request), dict(cancelled=True))
            self.assertEqual(planner.dispatch("/plan", dict(request, grasp_id="new")), "new result")
            solve.assert_called_once()

    def test_cancel_drains_active_hosts_without_scheduling_more(self):
        from concurrent.futures import CancelledError
        from threading import Barrier, Event
        from twin_compute import _schedule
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
        from planner_web import Planner
        planner = Planner(SimpleNamespace(live=False), None)
        planner.revision = "scene"
        planner.custom = True
        planner.cfg, planner.geom = {}, {"axis": [1, 0, 0]}
        request = dict(revision="scene", planner="pathway", algorithm="waypoints",
                       goals=[[1, 0, 90]], waypoint_goal=True)

        def solve(cfg, geom, server, progress, goal, *, checkpoint):
            self.assertFalse(planner.lock.locked())
            planner.geom["axis"][0] = 0
            self.assertEqual(geom["axis"][0], 1)
            with patch.object(wp, "preview", return_value="preview"):
                self.assertEqual(planner.dispatch("/plan", dict(request, waypoint_goal=False,
                                 preview_waypoint=True, speed=1.)), "preview")
            return "solved"

        with patch("rig.check_goal"), patch.object(wp, "endpoints", side_effect=solve):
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
        import posture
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
        from policy import NEWTONS_PER_KGF
        self.study.run = lambda *_: None
        self.study.progress = lambda _: None
        ref = dict(force_n=np.arange(6)*.1*NEWTONS_PER_KGF,
                   pose=np.full((20, 7), .03), held=False, rms=5.,
                   report=dict(axial_mm=1., angle_deg=80.))
        cfg = dict(length_mm=180, cylinder="arm_cyl_r20")
        geom = dict(center_mm=[0, -56, -110], axis=[0, 0, 1])
        with patch.object(pathway_web, "Search", return_value=self.study), patch.object(
                wp, "optimize_hold", return_value=ref) as solve:
            with self.assertRaises(ValueError):
                wp.endpoints(cfg, {}, None, None, [0, 0, 90])
            result = wp.endpoints(cfg, geom, None, None, [-1, 12, 80])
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
        with patch.object(pathway_web, "Search") as study, patch.object(wp, "search") as run:
            pathway_web.plan(cfg, {}, None, None, "waypoints")
            self.assertEqual(study.call_args.args[3:5], (-1, goal))
            self.assertEqual(run.call_args.args[-1], -1)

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
        with patch.object(pathway_web, "Search", return_value=self.study), patch.object(
                wp.rrt, "reachable", return_value=None):
            def run(label, paths):
                path, = paths
                self.assertEqual(path.shape, (3, 7))
                self.assertEqual(path[-1, -1], 8.)
                return [dict(xyz=np.zeros((1, 20, 3)), turn=np.zeros(2*HZ))]
            self.study.run = run
            result = wp.preview(self.study.cfg, {}, None, None, [point(False), point()], True)
            self.assertFalse(result["clear"])
            self.assertEqual(result["elapsed"], 2)

    def test_blocked_stage_retains_graph(self):
        self.study.run = lambda label, paths: [
            dict(xyz=np.zeros((1, 20, 3)), turn=np.zeros(1)) for _ in paths]
        with patch.object(wp.rrt, "reachable", return_value=None):
            result = wp.search(self.study, [point(False), point()], -1)
        self.assertEqual(result["blocked"], 1)
        self.assertFalse(result["trials"])
        self.assertEqual(result["graph"]["views"]["xyz"]["variance"], [0., 0.])
        self.assertTrue(all(n["status"] == "Blocked" for n in result["graph"]["nodes"][1:]))

    def test_branches_retain_history_and_respect_winding(self):
        for winding in (-1, 0, 1):
            shapes = []

            def run(label, paths):
                shapes.append([p.copy() for p in paths])
                return [dict(xyz=np.zeros((1, 20, 3)), turn=np.full(HZ, -190.)) for p in paths]

            def release(path):
                return dict(path_ok=self.study.sign == -1, terminal_rms_mm=0.)

            self.study.run, self.study.release = run, release
            with patch.object(wp.rrt, "reachable"), patch.object(wp.pathway, "measure"), \
                    patch.object(wp.pathway, "held", return_value=True), patch.object(
                        pathway_web, "motor_table"):
                result = wp.search(self.study, [point(False), point()], winding)
            nodes = result["graph"]["nodes"]
            self.assertEqual(len(nodes), 13)
            self.assertEqual(len(shapes[1]), 8)
            self.assertGreater(shapes[0][1][0, 6], shapes[0][0][0, 6])
            for p, n in zip(shapes[1], nodes[5:], strict=True):
                np.testing.assert_array_equal(p[:1], shapes[0][n["parent"]-1])
                self.assertEqual(p[-1, 6], 8.)
            self.assertEqual(self.study.sign, winding or -1)
            self.assertEqual(len(result["trials"]), 2 if winding == 1 else 1)
            self.assertEqual(result["trials"][0]["path_ok"], winding != 1)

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
        pathway_web.Search.release(study, path)
        self.assertEqual(calls, [1])
        first.update(path_ok=False, prediction=dict(wrapped=True))
        pathway_web.Search.release(study, path)
        self.assertEqual(calls, [1, 1])
