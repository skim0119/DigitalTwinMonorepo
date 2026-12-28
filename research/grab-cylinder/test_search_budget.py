"""Single-goal search budgets, independent of GPU speed or solver convergence."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import rrt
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

    def test_hybrid_budget_includes_action_cost(self):
        budget = rrt.HYBRID_BUDGET
        self.assertEqual(budget.action_weight, 1.)
        self.assertEqual((budget.rounds, budget.samples, budget.finalists), (5, 5, 8))
