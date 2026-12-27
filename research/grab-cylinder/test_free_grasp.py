import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import free_grasp
import offline_sweep
import pathway_web
import posture
import rrt


class FreeGraspTests(unittest.TestCase):
    def test_load_transfer_respects_bounds(self):
        study = SimpleNamespace(cfg=dict(speed=1, target_limit_kgf=3.5), load_refs=[])
        load = [3.5, 0, 0, 0, 0, 3.5]
        trial = dict(profile=dict(release=2), path_kgf=[[*load, 0], [*load, 8]])
        paths = free_grasp.variations(study, trial)
        self.assertTrue(any(len(p) == 3 and p[-1, 1] == p[-1, 4] == .3 for p in paths))
        for p in paths:
            self.assertTrue(np.all((p[:, :6] >= 0) & (p[:, :6] <= 3.5)))
            np.testing.assert_array_equal(p[-2, :6], p[-1, :6])
            self.assertEqual(p[-1, 6], 8)

    def test_reference_bank_keeps_loads_even_for_same_pose(self):
        archive = [(1, np.zeros(2), np.full(6, f), {}) for f in (1, 1.01, 3, 6, 9)]
        report = dict(admissible=True, turn=200, drift_mm=1, links=4)
        checks = [(report, [[0]*3])]*3 + [(dict(report, drift_mm=8), [[0]*3])]
        with patch.object(posture, "score_rows", return_value=checks):
            refs = posture.diverse_references(None, 1, archive)["references"]
        self.assertEqual([x["force_n"][0] for x in refs], [1, 6, 3])

    def test_steer_uses_selected_reference(self):
        refs = [dict(force_n=np.full(6, x)) for x in (1, 6)]
        study = SimpleNamespace(cfg=dict(speed=1), targets=[np.zeros(3), np.zeros(3)],
                                ref=refs[0], load_refs=refs)
        node = SimpleNamespace(path=np.empty((0, 7)))
        def steer(i):
            return next(rrt.steer(study, node, True, np.random.default_rng(5), study.targets[i]))
        self.assertGreater(steer(1).sum(), steer(0).sum())

    def test_measures_only_comparable_grasps_before_release(self):
        a = dict(path_ok=True, prediction=dict(winding=1, axial_mm=0, angle_deg=80),
                 hold_xyz_mm=[[0, 0, 0]], profile=dict(ticks=[0, 60, 120], release=2),
                 release=120, table=np.zeros((200, 6)))
        b = dict(a, table=a["table"].copy())
        with patch.object(pathway_web, "motor_table", side_effect=lambda cfg, x: (x["table"], {})):
            b["table"][121:] = 1
            self.assertEqual(free_grasp.compare({}, a, b)["hold_rms_kgf"], 0)
            b["table"][:61] = .3
            d = free_grasp.compare({}, a, b)
            self.assertTrue(d["distinct_approach"])
            self.assertFalse(d["distinct_hold"])
            b["table"][61:121, 1] = .5
            self.assertTrue(free_grasp.compare({}, a, b)["distinct_hold"])
            for change in (dict(path_ok=False), dict(hold_xyz_mm=[[4, 4, 0]]),
                           dict(prediction=dict(a["prediction"], winding=-1)),
                           dict(prediction=dict(a["prediction"], axial_mm=6))):
                self.assertFalse(free_grasp.compare({}, a, dict(b, **change))["same_grasp"])

    def test_free_plan_ignores_goal_and_preserves_family_order(self):
        def solve(study, algorithm):
            self.assertIsNone(study.goal)
            row = dict(path_ok=True, route_clear=True, prediction=dict(admissible=True,
                       rest=dict(ready=True), min_turn_deg=200+study.sign, hold_drift_mm=1))
            study.solutions = [row, dict(row, variant=True)]
            return row
        def init(study, cfg, geom, host, sign, goal, progress):
            study.goal, study.sign = goal, sign
        with patch.object(pathway_web.Search, "__init__", init), patch.object(
                pathway_web.Search, "search", solve):
            result = pathway_web.plan(dict(speed=1, goals=[[1, 10, 90]]), {}, None, None, "rrt_free")
            self.assertEqual(result["free_winding"], 0)
            for sign in (-1, 1):
                cfg = dict(speed=1, goals=[[-sign, 10, 90]], free_winding=sign)
                fixed = pathway_web.plan(cfg, {}, None, None, "rrt_free")
                self.assertEqual(fixed["free_winding"], sign)
                self.assertEqual([x["prediction"]["min_turn_deg"] for x in fixed["trials"]],
                                 [200+sign]*2)
        self.assertEqual([x["prediction"]["min_turn_deg"] for x in result["trials"]],
                         [201, 201, 199, 199])

    def test_no_opposite_winding_fallback(self):
        with patch.object(pathway_web, "Search") as search:
            search.return_value.search.side_effect = ValueError("No clear approach")
            cfg = dict(speed=1, goals=[], free_winding=-1)
            with self.assertRaisesRegex(ValueError, "No clear approach"):
                pathway_web.plan(cfg, {}, ["kole", "gulam"], None, "rrt_free")
            search.assert_called_once()
            self.assertEqual(search.call_args.args[2:5], (["kole", "gulam"], -1, None))
            for invalid in (True, 2, "1", None):
                with self.assertRaisesRegex(ValueError, "clockwise"):
                    pathway_web.plan(dict(cfg, free_winding=invalid), {}, None, None, "rrt_free")

    def test_count_placement_once(self):
        cases = offline_sweep.free_cases([dict(id="a", radius=40, goal=[1, 0, 90])])
        diff = dict(distinct_hold=True, distinct_approach=False)
        rows = [dict(case=c, result=dict(solutions=[{}, dict(differences=[diff])])) for c in cases]
        with patch("builtins.print"):
            self.assertEqual(list(offline_sweep.free_summary(rows)["all"]), [1, 1, 4, 1, 0])
        with self.assertRaises(ValueError):
            offline_sweep.free_summary(rows[:1])
