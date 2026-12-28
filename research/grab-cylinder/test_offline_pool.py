"""Offline benchmark validation without SSH, CUDA or arm access."""
import os
import unittest
from unittest.mock import Mock, patch
from contextlib import redirect_stdout
from io import StringIO

import numpy as np

import offline_pool as pool
import offline_sweep


def results():
    waves = pool.tune([1, 2], 2)
    events = [dict(event="request", waves=waves, version="a"),
              dict(event="ready", devices=["A", "B"], version="a")]
    for wave in waves:
        events.append(dict(event="start", widths=wave["widths"]))
        for gpu, n in enumerate(wave["widths"]):
            for case in wave["cases"]*wave["repeat"]:
                result = dict(path=[case["goal"]], path_ok=False, prediction={}, batches=[1])
                events.append(dict(event="plan", gpu=gpu, n=n, case=case, result=result))
            events.append(dict(event="summary", gpu=gpu, n=n, jobs=4,
                               seconds=10+(n if gpu == 0 else -n)))
    return events + [dict(event="done")]


class OfflineTests(unittest.TestCase):
    def test_spawn_pins_device_and_restores_parent_after_failure(self):
        def start():
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-child")
            raise OSError("spawn failed")

        worker = Mock(start=start)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-parent"):
            with self.assertRaisesRegex(OSError, "spawn failed"):
                pool.start_on_device(worker, "GPU-child")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-parent")

    def test_select_each_device_independently(self):
        self.assertEqual(pool.select(results()), [1, 2])

    def test_missing_cases_and_nondeterminism_invalidate_tuning(self):
        rows = results()
        with self.assertRaises(ValueError):
            pool.select(rows[:-1])
        with self.assertRaises(ValueError):
            pool.select(rows[:3]+rows[4:])
        rows[3]["result"]["path"] = [[1, 5, 90]]
        with self.assertRaises(ValueError):
            pool.select(rows)

    def test_short_queues_finish_on_the_single_planner(self):
        busy = {(0, i) for i in range(14)} | {(1, 0)}
        self.assertTrue(pool.reserve_tail([16, 1], 0, 6, busy))
        self.assertFalse(pool.reserve_tail([16, 1], 0, 9, busy))
        self.assertFalse(pool.reserve_tail([16, 1], 1, 1, busy))
        self.assertFalse(pool.reserve_tail([2, 2], 0, 1, busy))

    def test_preflight_rejects_invalid_axes_and_goals(self):
        case = offline_sweep.grid()[0]
        for change in (dict(azimuth=float("nan")), dict(elevation=100),
                       dict(radius=16), dict(goal=[0, 0, 90]), dict(goal=[1, 91, 90])):
            with self.assertRaises(ValueError):
                pool.scene({**case, **change})

    def test_compare_requires_same_inputs_and_solver(self):
        case = offline_sweep.grid()[0]
        before = {"test": dict(case=case, shared={"solver": "a"})}
        for scene, version in ((dict(case, radius=60), "a"), (case, "b")):
            after = {"test": dict(case=dict(scene, algorithm="rrt_coverage"),
                                  shared={"solver": version})}
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                offline_sweep.compare(before, after)

    def test_geometries_and_workload(self):
        for wave in pool.tune([1, 2, 4, 8, 16], 2):
            self.assertGreaterEqual(len(wave["cases"])*wave["repeat"], max(wave["widths"]))
            for case, direction in zip(wave["cases"], [[1, 0, 0], [0, 0, 1]], strict=True):
                cfg, geom = pool.scene(case)
                np.testing.assert_allclose(geom["axis"], direction)
                self.assertIn("r20_side_z_mm", cfg)
                self.assertNotIn("point_tip", cfg)

    def test_grid_is_balanced_and_starts_clear(self):
        grid = offline_sweep.grid()
        with redirect_stdout(StringIO()):
            screened = offline_sweep.check(grid, skip_blocked=True)
        self.assertEqual(offline_sweep.check(screened), screened)
        self.assertEqual({c["radius"] for c in screened}, {20, 40, 60})
        self.assertEqual(len(grid), 3*len(offline_sweep.ELEVATIONS)*2*2)
        for a, b in zip(grid[::2], grid[1::2], strict=True):
            self.assertEqual(a["center"], b["center"])
            self.assertEqual((a["goal"][0], b["goal"][0]), (-1, 1))
            self.assertTrue(a["screen"] and b["screen"])
        for variant in (0, 1):
            pair = [c for c in grid if c["variant"] == variant and c["radius"] == 20
                    and c["goal"][0] == 1 and c["elevation"] in (74, 76)]
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0]["center"], pair[1]["center"])
            self.assertEqual(pair[0]["azimuth"], pair[1]["azimuth"])


if __name__ == "__main__":
    unittest.main()
