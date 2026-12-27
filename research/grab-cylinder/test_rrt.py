"""Deterministic RRT tests with synthetic forward traces and no devices."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

import pathway_web
import rrt
from path_rollout import HZ, POINT_TARGET, controls, pack


def study(sign=1, speed=1):
    cfg = dict(cylinder="arm_cyl_16mm", length_mm=180, speed=speed)
    geom = dict(center_mm=[10, 66, -105], axis=[1., 0., 0.])
    return pathway_web.Search(cfg, geom, None, sign, [sign, 0, 90], Mock())


def rollout(path, sign, turn):
    _, ends = controls(path)
    size = ends[-1]
    return dict(ticks=np.array(ends), ends=np.array(ends),
                xyz=np.zeros((len(ends), 20, 3)), gap=np.ones(size), sep=np.ones(size),
                turn=np.full(size, sign * turn), links=np.full(size, 4),
                grasp=np.array([0., 90.]))


class RRTTest(unittest.TestCase):
    def test_hybrid_refines_variable_depth_then_verifies(self):
        s = study(speed=.5)
        s.target = np.zeros((20, 3))
        s.targets = [s.target]
        roots = [np.array([[v]*6+[.4]]*i) for i, v in enumerate((.2, .6), 1)]
        batches = []

        def run(label, paths):
            batches.append(paths)
            return [rollout(s.timed(p), 1, 160 if len(batches) == 1 else 195) for p in paths]

        s.run = run
        s.release = Mock(return_value="verified")
        with patch.object(rrt, "finalists", return_value=roots):
            self.assertEqual(rrt.hybrid(s), "verified")
        self.assertEqual([len(b) for b in batches], [2, 16, 8])
        for p in batches[1]:
            np.testing.assert_array_equal(p[:-2], roots[len(p)-2][:-1])
            self.assertEqual(p[-1, 6], 1)
        for p in batches[-1]:
            self.assertEqual(p[-1, 6], 4)
        s.release.assert_called_once()

    def test_action_cost_matches_quantized_motor_travel(self):
        for values in ([.2001, .45, .45], [.8, .2, .45], [.1, .1, .1]):
            path = np.array([[v]*6 + [.4] for v in values])
            forces, _ = controls(path)
            travel = np.abs(np.diff(np.vstack((rrt.REST, forces)), axis=0)).sum()
            direct = np.abs(forces[-1] - rrt.REST).sum()
            self.assertAlmostEqual(rrt.action_cost(path), travel + (travel - direct))
            if values[-1] == values[-2]:
                self.assertEqual(rrt.action_cost(path), rrt.action_cost(path[:-1]))
        for bad in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                rrt.Budget(action_weight=bad)

    def test_regularization_trades_small_shape_error_for_less_reversal(self):
        xyz = np.zeros((20, 3))
        query = xyz, 200
        direct = rrt.Node(np.array([[.5]*6+[0]]), xyz+1, 200)
        detour = rrt.Node(np.array([[1.]*6+[0], [.5]*6+[0]]), xyz, 200)
        self.assertLess(detour.cost(query, 20, 0), direct.cost(query, 20, 0))
        self.assertLess(direct.cost(query, 20, 1), detour.cost(query, 20, 1))

    def test_held_wrap_outranks_cheaper_miss(self):
        s = study()
        s.targets = [np.zeros((20, 3))]
        s.target = s.targets[0]
        nodes = [rrt.Node(np.array([[v]*6+[0]]), s.target, 200) for v in (.2, 2.)]
        s.run = lambda label, paths: [rollout(p, 1, 181 if p[0,0] > 1 else 179)
                                      for p in paths]
        s.release = lambda path: path
        with patch.object(rrt, "grow", return_value=nodes):
            self.assertEqual(rrt.regularized(s)[0,0], 2.)

    def test_slow_preview_can_reverse_within_segment_limit(self):
        s = study(speed=.1)
        limit = rrt.load_limit(s)
        path = np.array([[limit]*6 + [0], [0]*7])
        _, ends = controls(s.timed(path))
        self.assertLessEqual(ends[1] - ends[0], 30 * HZ)

    def test_distance_uses_shape_and_signed_winding(self):
        xyz = np.zeros((20, 3))
        node = rrt.Node(np.empty((0, 7)), xyz, 180)
        self.assertEqual(node.distance(xyz, 180, 20), 0)
        self.assertGreater(node.distance(xyz, -180, 20), node.distance(xyz+10, 180, 20))

    def test_expands_the_nearest_reachable_parent(self):
        s = study()
        s.targets = [np.zeros((20, 3))]
        s.ref["force_n"] = [5]*6
        s.start = np.zeros((20, 7))
        batches = []

        def run(label, paths):
            batches.append(paths)
            if len(batches) == 1:
                # The last two knots collide. Retain the safe prefixes.
                results = [rollout(p, 1, 0) for p in paths]
                for t in results:
                    t["gap"][t["ends"][1]] = -1
                results[0]["turn"][results[0]["ends"][1]-1] = 130
                return results
            # The second control lands nearer the sampled 200 degree state.
            return [rollout(paths[0], 1, 50), rollout(paths[1], 1, 170)]

        s.run = run
        nodes = rrt.grow(s, rrt.Budget(rounds=2, samples=1))
        np.testing.assert_array_equal(batches[1][0][:-1], batches[0][0][:2])
        np.testing.assert_array_equal(batches[2][0][:-1], batches[1][1])
        self.assertEqual(nodes[-1].turn, 170)

    def test_rejects_invalid_edges_even_from_the_root(self):
        s = study()
        s.targets = [np.zeros((20, 3))]
        s.ref["force_n"] = [0]*6
        s.start = np.zeros((20, 7))

        def run(label, paths):
            traces = [rollout(p, 1, 220) for p in paths]
            for t in traces:
                t["sep"][0] = 0
            return traces

        s.run = run
        with self.assertRaisesRegex(ValueError, "no clear approach"):
            rrt.search(s, rrt.Budget(rounds=1))

    def test_both_windings_hold_and_shared_release(self):
        for sign in (-1, 1):
            s = study(sign, .5)
            batches = []

            def compute(host, operation, cfg, geom, workers, progress, **options):
                if operation == "posture":
                    return dict(choices=[[dict(q=[], force_n=[5]*6, report=dict(turn=175),
                                               pose=np.zeros((20, 7)))]])
                self.assertEqual(operation, "path_rollout")
                self.assertIsNone(options["backward"])
                paths = options["paths"]
                batches.append(paths)
                traces = [pack(**rollout(p, sign, 195)) for p in paths]
                return dict(state=pack(), start_pose=np.zeros((20, 7)), traces=traces,
                            device="cpu", seconds=0, total_ticks=1, saved_ticks=0)

            with self.subTest(sign=sign), patch("twin_compute.compute", side_effect=compute), \
                    patch.object(s, "release", return_value="verified") as release:
                self.assertEqual(s.search("rrt"), "verified")
                release.assert_called_once()
                path = s.timed(release.call_args.args[0])
                self.assertTrue(any(len(set(map(len, batch))) > 1 for batch in batches))
                self.assertIn(path.tolist(), batches[-1])
                self.assertTrue(np.all((0 <= path[:, :6]) & (path[:, :6] <= POINT_TARGET)))
                _, ends = controls(path)
                self.assertEqual(ends[-1]-ends[-2], 8*HZ)
                np.testing.assert_array_equal(path[-2, :6], path[-1, :6])
