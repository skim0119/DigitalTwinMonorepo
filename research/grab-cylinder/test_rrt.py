"""Deterministic RRT tests with synthetic forward traces and no devices."""

import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import planning
import rrt
from path_rollout import HZ, POINT_TARGET, SUB, command_table, controls, pack


def study(sign=1, speed=1):
    cfg = dict(cylinder="arm_cyl_16mm", length_mm=180, speed=speed)
    geom = dict(center_mm=[10, 66, -105], axis=[1., 0., 0.])
    return planning.Search(cfg, geom, None, sign, [sign, 0, 90], Mock())


def rollout(path, sign, turn):
    _, ends = controls(path)
    size = ends[-1]
    return dict(ticks=np.array(ends), ends=np.array(ends),
                xyz=np.zeros((len(ends), 20, 3)), gap=np.ones(size), sep=np.ones(size),
                turn=np.full(size, sign * turn), links=np.full(size, 4),
                grasp=np.array([0., 90.]))


class RRTTest(unittest.TestCase):
    def test_tree_replay_tracks_real_branches_without_changing_the_plan(self):
        s = study(speed=.5)
        s.cfg["simulation_fit"] = "vfp"
        s.start = np.zeros((20, 7))
        ref = dict(pose=s.start, force_n=[5]*6, q=[], report={})
        previews = []

        def simulate(label, paths, *, full=False, **kwargs):
            traces = []
            for i, path in enumerate(paths):
                table, ends = command_table(path)
                ticks = np.arange(1, ends[-1]+1) if full else ends
                xyz = np.zeros((len(ticks), 20, 3))
                loads = table[(ticks-1)//SUB]
                xyz[:, :, :2] = (loads[:, None, :2]-loads[:, None, 3:5])*10
                gap = np.ones(ends[-1])*5
                if "Growing" in label and not i:
                    gap[-1] = -1
                traces.append(dict(ticks=ticks, ends=ends, xyz=xyz, gap=gap,
                                   turn=np.full(len(gap), 160.), links=np.full(len(gap), 4),
                                   sep=np.ones(len(gap)), grasp=np.array([0., 90.]),
                                   kgf=table, poses=None, normal=None))
            return traces

        with patch("twin_compute.compute", return_value=dict(choices=[[ref]])), \
                patch.object(s, "run", side_effect=simulate), \
                patch.object(planning, "Arm", return_value=Mock(fit="vfp")), \
                patch.object(planning, "observe_trace", return_value=dict(turn_deg=np.full(50000, 200.))), \
                patch.object(planning.preview, "contact_side", return_value="Left"), \
                patch.object(planning.preview, "frames", return_value=[]), \
                patch.object(planning, "outcome", return_value=dict(
                    wrapped=True, matched=True, admissible=True, rest=dict(ready=True), success=True)):
            plain = s.search()
            s.search_preview = previews.append
            result = s.search()
        self.assertEqual(plain["path_kgf"], result["path_kgf"])
        graph = result["rrt_graph"]
        self.assertEqual(len(previews), 1+5+3+1)
        self.assertEqual([p["label"] for p in previews], [f["title"] for f in graph["frames"][:-2]])
        for frame in graph["frames"]:
            for i in frame["ids"][1:]:
                self.assertIn(graph["nodes"][i]["parent"], frame["ids"])
        for preview in previews:
            for view in preview["views"].values():
                self.assertEqual(len(view["points"]), len(preview["nodes"]))
        blocked = [i for i in graph["frames"][1]["ids"] if graph["nodes"][i]["status"] == "Blocked"]
        self.assertEqual(len(blocked), 1)
        self.assertNotIn(blocked[0], graph["frames"][2]["ids"])
        self.assertFalse(any(n["parent"] in blocked for n in graph["nodes"]))
        self.assertEqual(len(graph["frames"][-1]["ids"]), len(result["path_kgf"])+1)
        json.dumps([graph, previews], allow_nan=False)

    def test_alignment_edits_only_closing_loads_and_rechecks_release(self):
        s = study(speed=.5)
        start = np.array([[.3]*6+[0.], [2.]*6+[0.], [2.]*6+[4.]])
        published = s.timed(start)
        near = dict(path_ok=True, path_kgf=published.tolist(), profile=dict(release=3),
                    prediction=dict(success=False, axial_mm=7., angle_deg=90., approach_gap_mm=10.))
        s.run = lambda _, paths: [rollout(s.timed(p), 1, 190.) for p in paths]
        s.release = Mock(side_effect=[dict(path_ok=False),
                                    dict(path_ok=True, prediction=dict(success=True))])
        self.assertTrue(rrt.align_hold(s, near)["aligned_hold"])
        self.assertEqual(s.release.call_count, 2)
        for call in s.release.call_args_list:
            path = s.timed(call.args[0])
            np.testing.assert_allclose(path[0], published[0])
            np.testing.assert_allclose(path[-2, :6], path[-1, :6])
            self.assertEqual(np.count_nonzero(path[-1, :6] != published[-1, :6]), 1)
            self.assertEqual(path[-1, 6], 8.)
        np.testing.assert_allclose(near["path_kgf"], published)
        s.release = Mock(return_value=dict(path_ok=False))
        self.assertIs(rrt.align_hold(s, near), near)
        s.run = Mock(side_effect=AssertionError("Unnecessary alignment"))
        near["prediction"]["axial_mm"] = 28.
        self.assertIs(rrt.align_hold(s, near), near)

    def test_early_seed_requires_a_full_goal_and_release(self):
        s = study(speed=.5)
        s.cfg.update(cylinder="arm_cyl_20mm", target_limit_kgf=3.)
        s.geom = dict(center_mm=[0., 51., -105.], axis=[1., 0., 0.])
        s.evaluate = Mock(return_value=dict(path_ok=True, prediction=dict(success=True)))
        with patch.object(rrt, "hybrid") as tree:
            self.assertTrue(rrt.coverage(s)["early_counterbend"])
            tree.assert_not_called()
        path, = s.evaluate.call_args.args[0]
        controls(path)
        self.assertEqual(path[-3, 6], 8.)
        self.assertLessEqual(path[:, :6].max(), 3.)
        np.testing.assert_allclose(path[-1, :6], rrt.REST)

        for ok in (False, True):
            s.evaluate.return_value = dict(path_ok=ok, prediction=dict(success=not ok))
            good = dict(path_ok=True, prediction=dict(wrapped=True, success=True))
            with patch.object(rrt, "hybrid", return_value=good) as tree:
                self.assertIs(rrt.coverage(s), good)
                tree.assert_called_once()

    def test_early_seed_respects_geometry_and_winding(self):
        s = study()
        s.cfg["cylinder"] = "arm_cyl_40mm"
        s.geom = dict(center_mm=[0., 63., -55.], axis=[1., 0., 0.])
        s.evaluate = Mock(return_value=dict(path_ok=False))
        self.assertIsNone(rrt.early_counterbend(s))
        self.assertEqual(s.evaluate.call_count, 2)
        s.evaluate.reset_mock()
        s.sign = -1
        self.assertIsNone(rrt.early_counterbend(s))
        s.sign = 1
        s.geom["center_mm"][2] = -111.
        self.assertIsNone(rrt.early_counterbend(s))
        s.evaluate.assert_not_called()

    def test_near_wide_barrels_get_a_stronger_counterbend(self):
        s = study()
        for radius in (40, 60):
            s.cfg["cylinder"] = f"arm_cyl_{radius}mm"
            s.geom = dict(center_mm=[0., radius+22., -55.], axis=[1., 0., 0.])
            near = list(rrt.sweep_paths(s))
            s.geom["center_mm"][1] += 12
            far = list(rrt.sweep_paths(s))
            self.assertGreater(len(near), len(far))
            for p in near:
                controls(p)
            self.assertTrue(any(len(p) == 3 and p[0, :6].max() == 2.4 for p in near))

    def test_lateral_entries_share_direct_release_and_full_verifier(self):
        def verify(sign, up):
            s = study(sign)
            s.cfg["cylinder"] = "arm_cyl_20mm"
            s.geom = dict(center_mm=[0., -56., -110.], axis=[0., 0., up])
            s.run = lambda _, paths: [rollout(p, sign, 188) for p in paths]
            s.evaluate = Mock(return_value=dict(path_ok=True, prediction=dict(success=True)))
            row = rrt.lateral_hold(s)
            self.assertTrue(row["lateral_hold"])
            s.evaluate.assert_called_once()
            exits = s.evaluate.call_args.args[0]
            self.assertEqual(len(exits), 1)
            for path in exits:
                controls(path)
                self.assertGreaterEqual(path[-3, 6], 8.)
                np.testing.assert_allclose(path[-2, :6], rrt.REST)
                np.testing.assert_allclose(path[-1, :6], rrt.REST)
            return exits[0]

        a = verify(1, 1)
        b = verify(-1, 1)
        np.testing.assert_allclose(b, verify(1, -1))
        np.testing.assert_allclose(a[-2:], b[-2:])

    def test_lateral_hold_rejects_partial_wrap_and_failed_release(self):
        s = study()
        s.cfg["cylinder"] = "arm_cyl_20mm"
        s.geom = dict(center_mm=[0., -56., -110.], axis=[0., 0., 1.])
        s.evaluate = Mock(return_value=dict(path_ok=False))
        s.run = lambda _, paths: [rollout(p, 1, 179) for p in paths]
        self.assertIsNone(rrt.lateral_hold(s))
        s.evaluate.assert_not_called()
        s.run = lambda _, paths: [rollout(p, 1, 185) for p in paths]
        self.assertIsNone(rrt.lateral_hold(s))
        self.assertTrue(s.evaluate.called)

    def test_sweep_uses_lateral_entry_and_mirrors_winding_at_vertical(self):
        def sweeps(sign, up):
            s = study(sign)
            s.cfg["cylinder"] = "arm_cyl_20mm"
            s.geom = dict(center_mm=[0., 56., -138.], axis=[0., 0., up])
            return list(rrt.sweep_paths(s))

        positive = sweeps(1, 1)
        negative = sweeps(-1, 1)
        reverse = sweeps(1, -1)
        for a, b in zip(negative, reverse, strict=True):
            np.testing.assert_allclose(a, b)
        for paths, side in ((positive, 1), (negative, -1)):
            for p in paths:
                controls(p)
            entry = next(p for p in paths if len(p) == 4)
            pull = entry[:, :6] @ np.cos(np.arange(6)*np.pi/3)
            self.assertGreater(pull[0]*side, 0)
            self.assertLess(pull[-1]*side, 0)

    def test_coverage_search_runs_the_same_release_verifier(self):
        s = study()
        s.ref["force_n"] = [1]*6
        s.targets = [np.zeros((20, 3))]
        s.target = s.targets[0]
        s.start = np.zeros((20, 7))
        s.release = Mock(return_value="checked")
        batches = []

        def simulate(label, paths):
            batches.append(len(paths))
            return [rollout(path, 1, 150) for path in paths]

        s.run = simulate
        self.assertEqual(rrt.hybrid(s, rrt.Budget(coverage=True)), "checked")
        self.assertGreater(batches[0], len(list(rrt.seed_paths(s))))
        self.assertEqual(batches[1:6], [10]*5)
        self.assertGreaterEqual(batches[-3], 8)
        self.assertEqual(batches[-2:], [16, 16])
        self.assertEqual(s.release.call_args.args[0][-1, 6], 8.)

    def test_wider_search_preserves_success_and_skips_unnecessary_releases(self):
        def result(ok):
            pred = dict(wrapped=ok, matched=ok, success=ok, admissible=True,
                        rest=dict(ready=True), min_turn_deg=190 if ok else 100)
            return dict(prediction=pred, route_clear=True, path_ok=ok)
        s = study()
        s.optimize_release = Mock()
        for first in (True, False):
            with patch.object(rrt, "hybrid", side_effect=[result(first), result(True)]) as fn:
                winner = rrt.coverage(s)
                self.assertTrue(winner["path_ok"])
                self.assertEqual(winner["wider_approach"], not first)
                self.assertEqual(fn.call_count, 1 if first else 2)
        s.optimize_release.assert_not_called()

    def test_blocked_approach_still_gets_an_independent_retry(self):
        s = study()
        good = dict(path_ok=True, prediction=dict(wrapped=True, success=True))
        with patch.object(rrt, "hybrid", side_effect=[rrt.NoApproach(), good]):
            self.assertTrue(rrt.coverage(s)["wider_approach"])
        with patch.object(rrt, "hybrid", side_effect=rrt.NoApproach()):
            with self.assertRaises(rrt.NoApproach):
                rrt.coverage(s)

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
            self.assertEqual(rrt.hybrid(s)[0,0], 2.)

    def test_hybrid_prefers_less_travel_in_cem_and_final_hold(self):
        s = study()
        s.target = np.zeros((20, 3))
        s.targets = [s.target]
        detour = np.array([[1.]*6+[0], [.5]*6+[0]])
        direct = np.array([[.5]*6+[0]])
        s.run = lambda label, paths: [rollout(p, 1, 200) for p in paths]
        s.release = lambda path: path
        with patch.object(rrt, "finalists", return_value=[detour, direct]) as roots, \
                patch.object(rrt, "verify", wraps=rrt.verify) as verify:
            winner = rrt.hybrid(s)
            self.assertEqual(roots.call_args.args[1].action_weight, 1.)
            np.testing.assert_array_equal(winner[:-1], direct)
            self.assertEqual(verify.call_args.args[2].action_weight, 1.)

        # The first root is always retained. The other slot must go to
        # the cheap approach even when an equally good detour came first.
        longer = np.array([[2.]*6+[0], [.5]*6+[0]])
        with patch.object(rrt, "finalists", return_value=[longer, detour, direct]), \
                patch.object(rrt, "verify") as verify, \
                patch.object(rrt.pathway, "objective", return_value=(
                    100., dict(admissible=True, links=4, turn=200., drift_mm=0.))):
            rrt.hybrid(s, rrt.Budget(finalists=2, action_weight=1.))
            np.testing.assert_array_equal(verify.call_args.args[1][1], direct)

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
