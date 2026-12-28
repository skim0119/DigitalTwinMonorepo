"""Offline core regressions independent of the browser and rig."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import planning
from path_rollout import controls


class PlanningTest(unittest.TestCase):
    def test_core_does_not_load_the_browser_or_recorder(self):
        # Discovery may have already loaded the UI in this interpreter.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, planning; "
                "assert not {'planner_web', 'pathway_web', 'collect_rig', 'pi_run'}.intersection(sys.modules)",
            ],
            cwd=Path(__file__).parent,
            check=True,
        )

    def test_single_winding_receives_every_selected_machine(self):
        cfg = dict(goals=[[-1, 0, 90]], speed=1)
        with patch.object(planning, "Search") as search:
            search.return_value.search.return_value = dict(speed=1)
            planning.plan(cfg, {}, ["kole", "other", None], Mock())
        search.assert_called_once()
        self.assertEqual(search.call_args.args[2], ["kole", "other", None])
        self.assertEqual(search.call_args.args[3], -1)

    def test_autonomous_pipeline(self):
        def rollout(label, paths, backward=False, full=False):
            runs = []
            for path in paths:
                kgf, ends = controls(path)
                ticks = np.arange(1, len(kgf) + 1)
                runs.append(
                    dict(
                        ticks=ticks,
                        ends=np.array(ends),
                        turn=np.full(len(ticks), -200.0),
                        links=np.full(len(ticks), 4),
                        gap=np.full(len(ticks), 2.0),
                        sep=np.ones(len(ticks)),
                        xyz=np.zeros((len(ticks), 20, 3)),
                        grasp=np.array([0, 90]),
                    )
                )
            return runs

        geom = dict(center_mm=[10, 66, -105], axis=[1.0, 0.0, 0.0])
        search = planning.Search(
            dict(speed=1, length_mm=180, cylinder="arm_cyl_16mm"),
            geom,
            None,
            -1,
            [-1, 0, 90],
            Mock(),
        )
        search.start = np.zeros((20, 7))
        ref = dict(pose=np.zeros((20, 7)), q=[], force_n=[0] * 6, report=dict(turn=200))
        reply = dict(choices=[[ref, dict(ref, pose=np.ones((20, 7)))]])
        with (
            patch("twin_compute.compute", return_value=reply) as compute,
            patch.object(search, "run", side_effect=rollout),
            patch.object(
                search, "release", return_value=dict(path_ok=True, prediction=dict(success=True))
            ) as release,
        ):
            search.search()
            result = release.call_args.args[0]
        self.assertEqual(compute.call_args.kwargs["requests"], [[-1, 0, 90]])
        self.assertEqual(len(search.targets), 2)
        self.assertEqual(result[-1, 6], 8)
        np.testing.assert_array_equal(result[-1, :6], result[-2, :6])
