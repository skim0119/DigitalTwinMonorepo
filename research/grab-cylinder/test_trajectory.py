"""Dynamic planner regression tests, with no mocap, camera or motor IO."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from batch import SCALE, Servo, track
from goals import BASE, WARM, approach, ramp
import mpc
from opposite import PLANS
from planner_web import Planner
from plant import COEFFICIENTS
from policy import FPS, MAPPING, checked_rates
import trajectory as tr


def fixture():
    planner = Planner(SimpleNamespace(live=True, profile="setup.json", workers=4), None)
    values = dict(
        center=[63.4, 19.5, -72.2],
        yaw=152,
        elevation=14,
        roll=0,
        radius=20,
        length=180,
        pair=29.5,
        tip=8,
    )
    snap = planner.custom_scene(values)
    return planner, dict(
        revision=snap["revision"], optimize=True, goals=[], speed=1, rounds=1
    )


class TrajectoryTest(unittest.TestCase):
    def test_legacy_round_trip_and_motor_history(self):
        ticks = np.array([0, 54, 93, 129, 204, 264, 408])
        v = PLANS[-1][:3]
        trial = dict(
            knots_60hz=ticks.tolist(),
            release=204,
            bend_knots_N_deg=[[0, 0], *v, v[-1], [0, 0], [0, 0]],
        )
        steps = tr.Motion.from_trial(trial).steps()
        np.testing.assert_array_equal(
            steps, ramp(ticks / FPS, trial["bend_knots_N_deg"])
        )
        np.testing.assert_array_equal(steps[:204], approach(v))
        full = np.vstack([WARM, steps])
        expected = track(full, np.random.default_rng(4))
        servo = Servo(len(full), np.random.default_rng(4))
        applied = np.vstack(
            [servo.advance(chunk) for chunk in np.split(full, [2, 91, 224])]
        )
        np.testing.assert_array_equal(applied, expected["applied_n"])
        np.testing.assert_array_equal(servo.issued, expected["issued_steps"])
        np.testing.assert_array_equal(servo.sensed, expected["measured_n"])

    def test_opposing_release_preserves_approach_and_hold(self):
        planner, _ = fixture()
        motion = next(
            tr.global_routes(
                dict(planner.cfg, speed=0.75), planner.geom, np.random.default_rng(18)
            )
        )
        steps = motion.steps()
        release = motion.bounds()["release"]
        for variant in tr.openings(motion, 0.75):
            refined = variant.steps()
            np.testing.assert_array_equal(refined[:release], steps[:release])
            self.assertGreater(variant.bounds()["stop"], release + FPS)
            np.testing.assert_allclose(refined[-FPS:] * SCALE, BASE)
            checked_rates(np.vstack([WARM, refined]))

    def test_gap_only_counts_links_between_contacts(self):
        sim = dict(
            active=np.array([[0, 1, 0, 1, 0], [1, 0, 0, 0, 0]], bool),
            gap_mm=np.array([[89, 0, 6, 0, 17], [0, 60, 70, 80, 90]]),
            forces_n=np.ones((2, 6)),
        )
        p = tr.contact_metrics(sim, 0, 2)
        self.assertEqual(p["gap_max_mm"], 6)
        self.assertEqual(p["gap_mean_mm"], 2)

    def test_diversity_retains_distinct_winding(self):
        def candidate(d, z, score):
            return tr.Candidate(
                None, dict(winding=d, side="Near"), np.full((20, 3), z), score
            )

        same = candidate(1, 0, 99)
        other = candidate(-1, 0.001, -300)
        selected = tr.diverse([same, candidate(1, 0.03, 93), other], 2, None)
        self.assertIs(selected[0], same)
        self.assertIs(selected[1], other)

    def test_high_sweep_is_mirrored_and_replayable(self):
        def motions(sign):
            return list(tr.preview.lift_routes(0, sign, 0.75, np.random.default_rng(18)))

        left, right = motions(-1), motions(1)
        self.assertEqual(len(left), 32)
        for (ticks, effort, k), (_, mirror, _) in zip(left, right, strict=True):
            np.testing.assert_allclose(effort, mirror[:, [0, 5, 4, 3, 2, 1]], atol=1e-10)
            np.testing.assert_array_equal(effort[k], effort[k - 1])
            np.testing.assert_array_equal(effort[-2:], 0)
            self.assertLessEqual(effort.max() + BASE, tr.MAX_TENDON_FORCE_N)
            trial = dict(knots_60hz=ticks.tolist(), release=int(ticks[k]),
                         tendon_knots_n=(effort + BASE).tolist())
            m = tr.Motion(ticks, effort, k, "High sweep")
            np.testing.assert_array_equal(m.steps(), tr.preview.replay_steps(trial))
            np.testing.assert_array_equal(m.steps(), tr.Motion.from_trial(trial).steps())

    def test_selecting_other_winding_keeps_it_for_refinement(self):
        goal = [-1, 42, 76]

        def row(sign):
            report = dict(winding=sign, side="Near", turn=130)
            return 10, np.zeros((20, 3)), dict(prediction=report, goal=goal)

        match, other = tr.preview.select([row(1), row(-1)], goal)
        self.assertEqual(match["goal"], goal)
        self.assertIsNone(other["goal"])
        self.assertEqual(other["prediction"]["min_turn_deg"], 130)
        # If the requested winding was never found, keep searching for it.
        fallback, = tr.preview.select([row(1)], goal)
        self.assertEqual(fallback["goal"], goal)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_default_overhand_wrap_and_release(self):
        planner, _ = fixture()
        planner.custom_scene(dict(center=[37, -55, -137], yaw=-151.5, elevation=31.3,
                                  roll=0, radius=20, length=180, pair=29.5, tip=8))
        cfg, geom = dict(planner.cfg, speed=1), planner.geom
        motion = next(m for m in tr.global_routes(cfg, geom, np.random.default_rng(18))
                      if m.family == "High sweep")
        model = tr.preview.preload(tr.scene(cfg, geom))
        sim = tr.trace(model, tr.forces(motion.steps(), WARM))
        report = tr.assess(model.target, sim, motion.bounds(), None, cfg, geom)
        self.assertTrue(tr.feasible(report), report)
        self.assertEqual((report["winding"], report["side"]), (-1, "Far"))
        self.assertTrue(report["wrapped"], report)
        i = np.flatnonzero(sim["active"].any(axis=1))[0]
        hit = sim["contact"][i, sim["active"][i], :3].mean(axis=0)
        radial = hit * 1000 - geom["center_mm"]
        axis = np.array(geom["axis"])
        self.assertGreater((radial - (radial @ axis) * axis)[2], 10)

    def test_winding_precedes_position_for_both_directions(self):
        for direction in (-1, 1):
            goal = [direction, 0, 90]

            def hold(sign, turn, offset):
                report = dict(winding=sign, turn=turn, side="Near",
                              wrapped=turn > 180, axial_mm=offset)
                return tr.Candidate(None, report, np.zeros((20, 3)), -2 * abs(offset))

            opposite = hold(-direction, 240, 0)
            centered = hold(direction, 100, 0)
            deep = hold(direction, 175, 60)
            choices = [opposite, centered, deep]
            self.assertIs(tr.diverse(choices, 1, goal)[0], deep)
            same_turn = hold(direction, 175, 5)
            self.assertIs(tr.diverse([deep, same_turn], 1, goal)[0], same_turn)
            deep.report["friction_check"] = {"-1%": ["wrap lost"]}
            self.assertIs(tr.diverse(choices, 1, goal)[0], centered)

    def test_reject_stale_and_nonpreview_mpc(self):
        planner, body = fixture()
        with self.assertRaisesRegex(ValueError, "material fit"):
            planner.dispatch("/plan", dict(body, fit="missing"))
        with patch("trajectory.search", return_value=dict(trials=[{}])):
            result = planner.dispatch("/plan", body)
        args = dict(body, plan_id=result["plan_id"], index=0)
        for fields in [
            dict(index=-1),
            dict(index=True),
            dict(markers="other"),
            dict(seed=-2),
            dict(plan_id="old"),
            dict(revision="old"),
        ]:
            with self.assertRaises(ValueError):
                planner.dispatch("/mpc", dict(args, **fields))
        with self.assertRaises(ValueError):
            planner.dispatch("/run", dict(args, session="old", confirm=True))
        with patch("preview.discover", return_value=[]):
            planner.dispatch("/plan", dict(body, optimize=False))
        with self.assertRaisesRegex(ValueError, "changed"):
            planner.dispatch("/mpc", args)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_search_and_feedback(self):
        planner, body = fixture()
        routes = list(
            tr.global_routes(
                dict(planner.cfg, speed=1), planner.geom, np.random.default_rng(18)
            )
        )
        self.assertEqual(len(routes), 248)
        self.assertEqual(
            {m.family for m in routes}, {"Sweep", "Direct", "Over", "Tip sweep", "High sweep"}
        )
        # Use a small subset of routes to exercise the actual dynamic solver in CI.
        original = tr.search

        def short(*args, **opts):
            return original(*args, **opts, generations=1, population=16)

        direct = [m for m in routes if m.family == "Direct"]
        sweeps = [m for m in routes if m.family == "Sweep"]
        with (
            patch("trajectory.global_routes", return_value=[direct[44], sweeps[3]]),
            patch("trajectory.search", short),
        ):
            result = planner.dispatch("/plan", body)
        json.dumps(result, allow_nan=False)
        trial = result["trials"][0]
        self.assertEqual(result["search"]["candidates"], 18)
        self.assertTrue(tr.feasible(trial["prediction"]))
        self.assertEqual(set(trial["prediction"]["friction_check"]), {"-1%", "+1%"})
        self.assertEqual(
            set(trial["prediction"]["model_check"]), set(tr.preview.fits()) - {"vfp"}
        )
        motion = tr.Motion.from_trial(trial)
        steps = motion.steps()
        checked_rates(np.vstack([WARM, steps]))
        self.assertEqual(len(steps), trial["stop"])
        actual = planner.dispatch(
            "/mpc", dict(body, plan_id=result["plan_id"], index=0, markers="tip")
        )
        json.dumps(actual, allow_nan=False)
        self.assertIsNone(planner.job)
        self.assertEqual(actual["marker_links"], [-1])
        self.assertGreater(len(actual["score_links"]), 1)
        fixed, closed = actual["fixed"], actual["mpc"]
        np.testing.assert_allclose(
            fixed["targets_n"], steps[:, MAPPING] * SCALE, atol=1e-6
        )
        self.assertTrue(any(row["changed"] for row in closed["decisions"]))
        self.assertNotEqual(fixed["targets_n"], closed["targets_n"])
        self.assertEqual(fixed["measured_n"][0], closed["measured_n"][0])
        self.assertEqual(len(closed["frames"]), len(trial["frames"]))
        for run in (fixed, closed):
            checked_rates(np.vstack((WARM, run["issued_steps"])))
            np.testing.assert_allclose(
                run["targets_n"][motion.ticks[-2] :], BASE, atol=1e-6
            )
        self.assertEqual(
            len(closed["decisions"]), len(range(0, int(motion.ticks[-2]), mpc.INTERVAL))
        )
