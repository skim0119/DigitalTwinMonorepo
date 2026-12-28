"""Single-goal search budgets, independent of GPU speed or solver convergence."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import pathway
import pathway_web
import posture


class SearchBudgetTest(unittest.TestCase):
    def test_posture_budget_includes_mutations(self):
        arm = SimpleNamespace(target=SimpleNamespace(height_mm=180))
        report = dict(admissible=True, links=4, drift_mm=1, turn=210,
                      axial_mm=0, angle_deg=90)
        seed = (np.zeros((19, 3)), np.ones(6))
        for count in (2, 14):
            with self.subTest(count=count), patch.object(posture, "seeds", return_value=[seed]*count), \
                    patch.object(posture, "seeded", return_value=arm), \
                    patch.object(posture, "metrics", return_value=report):
                arm.predict_from = lambda *args: [(np.zeros((1, 20, 3)), np.zeros((1, 20)))]*8
                def score(arm, rows, sign, ticks, *args, poses=False):
                    if ticks == 8*posture.HZ:
                        return [(report, np.zeros((20, 3)))]*len(rows)
                    return [report]*len(rows)

                with patch.object(posture, "evaluate", side_effect=score):
                    result = posture.conditioned(arm, 1, [[1, 0, 90]], 3, lambda _: None,
                                                 compact=True)
                self.assertEqual((result["screened"], result["verified"]), (16, 8))

    def simulate(self, matched, release_ok):
        cfg = dict(length_mm=180, speed=1)
        geom = dict(center_mm=[10, 66, -105], axis=[1., 0., 0.])
        search = pathway_web.Search(cfg, geom, None, 1, [1, 0, 90], lambda _: None)
        search.family = 1
        ref = dict(q=[], force_n=[1]*6, pose=np.zeros((20, 3)), report=dict(turn=210))
        batches = []

        def run(label, paths, **kwargs):
            batches.append(len(paths))
            if label == "Checking extended holds":
                self.assertTrue(np.all(paths[:, -1, 6] == 8))
            trace = dict(ends=np.arange(1, 7), ticks=np.arange(1, 7),
                         xyz=np.zeros((6, 20, 3)), gap=np.ones(6), sep=np.ones(6),
                         turn=np.full(6, 210), grasp=np.array([0, 90 if matched else 96]))
            return [trace]*len(paths)

        def release(paths, *, release_knot):
            batches.append(len(paths))
            ok = release_ok or batches.count(1) == 2
            return dict(path_ok=ok, prediction=dict(success=ok, rest=dict(ready=ok),
                        admissible=True, matched=ok, wrapped=True, min_turn_deg=210))

        search.run = run
        search.evaluate = release
        report = dict(admissible=True, links=4, turn=210, drift_mm=1)
        with patch.object(pathway_web.twin_compute, "compute", return_value=dict(choices=[[ref]])), \
                patch.object(pathway, "route_cost", return_value=0), \
                patch.object(pathway, "objective", return_value=(1, report)):
            self.assertTrue(search.search()["path_ok"])
        return batches

    def test_first_pass(self):
        self.assertEqual(self.simulate(False, True), [9, 16, 16, 16, 16, 16, 6, 16, 1])

    def test_early_match_still_checks_hold_and_release(self):
        self.assertEqual(self.simulate(True, True), [9, 16, 16, 6, 1])

    def test_failed_release_expands_only_finalists(self):
        self.assertEqual(self.simulate(True, False), [9, 16, 16, 6, 1, 4, 1])
