"""Synthetic traces only. No simulator or SSH sessions are started."""
import itertools
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

import guided_cem as cem
import planning
import planning_record
from path_rollout import HZ, RATE, REST, STEP, SUB, command_table


def shape(x):
    xyz = np.zeros((20, 3))
    xyz[:, 0] = x
    return xyz


def point(x, load, final=False):
    return dict(xyz=shape(x).tolist(), motor=[load]*6, final=final)


def scene():
    return dict(center_mm=[0, -56, -110], axis=[0, 0, 1])


class ContinuousTest(unittest.TestCase):
    def test_ordered_global_minimum(self):
        xyz = np.array([shape(x) for x in [0, 9, 6, 1, 4, 2, 3]])
        # The individually closest visits are in the wrong order.
        for values in ([], [1], [1, 9], [5, 1, 4], [4, 4, 4, 4, 4]):
            targets = [shape(x) for x in values]
            ids, errors = cem.passages(xyz, targets)
            self.assertTrue(np.all(np.diff(ids) > 0))
            expected = min(sum(abs(xyz[i, 0, 0]-value) for i, value in zip(indices, values))
                           for indices in itertools.combinations(range(len(xyz)), len(values)))
            self.assertAlmostEqual(sum(errors), expected)
        with self.assertRaises(ValueError):
            cem.passages(xyz[:1], [shape(0), shape(1)])

    def test_matches_between_knots_and_excludes_hold_and_release(self):
        ticks = np.arange(1, 121)
        xyz = np.array([shape(i) for i in ticks])
        # The exact match at tick 51 is already in the hold.
        trace = dict(xyz=xyz, ticks=ticks, ends=np.array([20, 44, 84, 90, 100, 110, 120]))
        match = cem.match(trace, [shape(13), shape(51), shape(80)], -5, 80)
        np.testing.assert_allclose(np.array(match["waypoint_times_s"])*HZ, [13, 40, 80])
        np.testing.assert_allclose(match["waypoint_errors_mm"], [0, 11, 0])
        only = cem.match(trace, [shape(80)], -5, 80)
        self.assertEqual(only["waypoint_errors_mm"], [0.])

    def test_spline_commands_quantized_and_slew_limited(self):
        rng = np.random.default_rng(17)
        for _ in range(12):
            v = np.r_[rng.uniform(0, 2., (5, 6)).ravel(), rng.uniform(2, 8), rng.uniform(.2, .7)]
            path = cem.approach(v, 2., .65)
            table, ends = command_table(path)
            np.testing.assert_allclose(table[0], REST)
            np.testing.assert_allclose(table/STEP, np.round(table/STEP), atol=1e-8)
            self.assertTrue(np.all(np.diff(ends) > 0))
            self.assertLessEqual(table.max(), 2.)
            self.assertGreaterEqual(table.min(), 0.)
            self.assertLessEqual(np.abs(np.diff(table, axis=0)).max()*RATE, .65+1e-7)

    def test_full_population_and_replay(self):
        self.exercise(True)

    def test_direct_verification(self):
        self.exercise(False)

    def exercise(self, fallback):
        hosts = ["kole", "gulam"]
        cfg = dict(speed=1., length_mm=180, cylinder="arm_cyl_r20", simulation_fit="vfp",
                   goals=[[-1, 14, 101]])
        shapes = [point(10, .2), point(20, .9), point(30, 1.5, True)]
        batches = []
        returns = []
        full_paths = []

        checkpoint = object()

        def run(study, label, paths, backward=False, full=False, *, freeze_knot=None, resume=None):
            self.assertEqual(study.host, hosts)
            self.assertFalse(backward)
            study.start = np.zeros((20, 7))
            if label.startswith("Reverse"):
                self.assertIs(resume, checkpoint)
                returns.append(paths)
            elif not full:
                batches.append(paths)
            else:
                full_paths.extend(paths)
                self.assertIsNone(resume)
            traces = []
            for path in paths:
                table, ends = command_table(path)
                n = len(table)*SUB
                ticks = np.arange(1, n+1) if full else np.unique(
                    np.r_[np.arange(HZ//10, n+1, HZ//10), ends])
                xyz = np.zeros((len(ticks), 20, 3))
                xyz[:, :, 0] = np.minimum(30., ticks[:, None]/4.)
                if full or label.startswith("Reverse"):
                    held = ends[np.flatnonzero(path[:,6]==8)[0]]
                    after = ticks > held
                    xyz[after, :, 0] = np.maximum(0., 30.-(ticks[after, None]-held)/4.)
                traces.append(dict(ticks=ticks, ends=ends, xyz=xyz, kgf=table,
                    grasp=np.array([50. if fallback and not full else 14., 101.]), gap=np.full(n, 5.), sep=np.ones(n),
                    turn=np.full(n, -200.), links=np.full(n, 4),
                    poses=None, normal=None))
            if freeze_knot is not None:
                traces[0]["held_origin"] = checkpoint
            return traces

        def observe(*args):
            return dict(turn_deg=np.full(len(args[1])*SUB, -200.))

        def outcome(*args):
            return dict(wrapped=True, matched=True, admissible=True, approach_gap_mm=5.,
                        rest=dict(ready=not fallback or len(full_paths)>1), success=True)

        with patch.object(planning.Search, "run", run), patch.object(planning, "Arm", return_value=Mock(fit="vfp")), \
                patch.object(planning, "observe_trace", observe), patch.object(planning, "outcome", outcome), \
                patch.object(planning.preview, "contact_side", return_value="Left"), \
                patch.object(planning.preview, "frames", return_value=[]), \
                patch("twin_compute.compute", side_effect=AssertionError("Unexpected host call")):
            previews = []
            result = planning.plan(dict(cfg, waypoints=shapes), scene(), hosts, Mock(), "guided_cem",
                                   preview=previews.append)
        self.assertEqual(len(previews), len(batches)+len(returns))
        for preview in previews:
            nodes = preview["nodes"]
            self.assertTrue(all(0 <= n["parent"] < i for i, n in enumerate(nodes) if i))
            for view in preview["views"].values():
                self.assertEqual(len(view["points"]), len(nodes))
                self.assertEqual(len(view["targets"]), 3)
            json.dumps(preview, allow_nan=False)
        self.assertEqual(len(batches), 1+cem.GENERATIONS if fallback else 1)
        self.assertEqual(len(batches[0]), 8)
        for a in batches[1:]:
            self.assertEqual(len(a), cem.POPULATION)
            np.testing.assert_allclose([p[-1,6] for p in a], cem.SCREEN_HOLD)
        demo = batches[0][-cem.GUIDED_BATCH]
        expected = np.array([[load]*6+[0.] for load in (.2,.9,1.5)])
        np.testing.assert_array_equal(command_table(demo[:-1])[0], command_table(expected)[0])
        for i in range(3 if fallback else 0):
            self.assertGreater(np.std([p[i,0] for p in batches[1][-cem.GUIDED_BATCH:]]), 0)
        self.assertEqual(len(returns), cem.RETURN_ROUNDS if fallback else 0)
        self.assertEqual(len(full_paths), 2 if fallback else 1)
        boundary = np.flatnonzero(full_paths[0][:,6]==8)[0]+1
        flipped = full_paths[0]
        np.testing.assert_array_equal(flipped[boundary:-2,:6], flipped[boundary-3::-1,:6])
        self.assertEqual(full_paths[0][boundary-1, 6], 8.)
        for batch in returns:
            for path in batch:
                np.testing.assert_array_equal(path[:boundary], full_paths[0][:boundary])
                np.testing.assert_allclose(path[-2:, :6], np.tile(REST, (2, 1)))
        np.testing.assert_allclose(full_paths[0][-2:, :6], np.tile(REST, (2, 1)))
        trial, = result["trials"]
        self.assertEqual(trial["return_errors_mm"], [0., 0.])
        np.testing.assert_allclose(np.array(trial["return_times_s"])*HZ,
                                   (trial["release"]+1)*SUB+np.array([40, 80]))
        self.assertTrue(trial["path_ok"])
        self.assertEqual(trial["waypoint_errors_mm"], [0., 0., 0.])
        np.testing.assert_allclose(np.array(trial["waypoint_times_s"][:2])*HZ, [40, 80])
        self.assertEqual(result["algorithm"], "guided_cem")
        search = planning_record.snapshot(result, cfg, scene(), hosts)
        job = dict(trials=[{}])
        planning_record.attach(job, search, 0)
        saved = job["trials"][0]["planning"]["search"]
        self.assertEqual(len(saved["search_history"]), sum(map(len, batches)))
        self.assertEqual(saved["timing"]["stopped_early"], not fallback)
        self.assertIsNotNone(saved["timing"]["first_verified_s"])
        self.assertEqual(len(saved["candidates"][0]["release_search"]["history"]),
                         len(returns)*cem.RETURN_BATCH+1)
        self.assertEqual(saved["waypoints"], shapes)
        self.assertEqual(saved["candidates"][0]["path_kgf"], trial["path_kgf"])
        self.assertNotIn("frames", saved["candidates"][0])
        shapes.clear()
        self.assertEqual(len(saved["waypoints"]), 3)
        json.dumps(job, allow_nan=False)
        job.update(session="test")
        job["trials"][0]["source"] = dict(plan_id="test")
        planning_record.require_metadata(job)
        with TemporaryDirectory() as folder:
            planning_record.write(Path(folder), job, "complete", [dict(target_kgf=[.1]*6)])
            record = json.loads((Path(folder)/"planning.json").read_text())
            self.assertEqual(record["trials"][0]["planning"]["search"]["timing"], result["timing"])
            self.assertEqual(record["commands"][0]["target_kgf"], [.1]*6)
        del job["trials"][0]["planning"]
        with self.assertRaisesRegex(ValueError, "Missing planning snapshot"):
            planning_record.require_metadata(job)
        self.assertEqual(result["graph"]["nodes"][trial["waypoint_node"]]["status"], "Verified")
        graph = result["graph"]
        nodes = graph["nodes"]
        for view in graph["views"].values():
            self.assertEqual(len(view["points"]), len(nodes))
            self.assertEqual(len(view["targets"]), 3)
        index = trial["return_node"]
        for stage in range(3):
            node = nodes[index]
            self.assertEqual(node["stage"], stage)
            self.assertEqual(node["release"], trial["waypoint_node"])
            self.assertEqual(node["xyz"][0][0], stage*10)
            self.assertEqual(node["motor"], command_table(trial["path_kgf"])[0][
                (round(node["seconds"]*HZ)-1)//SUB].tolist())
            index = node["parent"]
        self.assertEqual(index, trial["waypoint_node"])
        self.assertEqual(sum("cost" in n for n in nodes if "release" in n),
                         len(returns)*cem.RETURN_BATCH)
        json.dumps(result, allow_nan=False)
