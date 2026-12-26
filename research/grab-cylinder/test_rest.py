from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from importlib.util import find_spec
import unittest
from unittest.mock import Mock, patch

import numpy as np
from goals import predict_map
from opposite import case, PLANS
from plant import Arm, COEFFICIENTS
from policy import FPS, MAPPING, MOTOR, inputs, rollout, schedule
from rest import Move, assess, idle, pulse, rest_info, solve
from rest_demo import WAIT, replay
from show import ContactArm, progress
from task import encode
from instrumentation import Plant


class BatchDispatchTest(unittest.TestCase):
    @patch.dict("os.environ", SPIROB_BATCH_SIZE="3")
    def test_rejections_keep_their_index_and_failed_chunk_is_isolated(self):
        arm = Mock(device="cuda:0", validate=Arm.validate)
        arm.predict_many.side_effect = [
            [(10, 1), (20, 2)], FloatingPointError(), [(70, 7)]
        ]

        def commands(i):
            return np.full((4, 6), -1 if i == 1 else i)

        def score(i, sim=None):
            return sim if sim is not None else f"serial {i}"

        with patch("goals.observe_trace", side_effect=lambda a, f, s, p, n: p):
            results = list(predict_map(None, arm, range(7), commands, score))
        self.assertEqual(results, [10, "serial 1", 20, "serial 3", "serial 4", "serial 5", 70])


@unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
class RestTest(unittest.TestCase):
    def test_batched_contact_matches_independent_forks(self):
        arm = Arm(case(), device="cpu")
        arm.advance(np.zeros((33, 6)))
        start = tuple(field.copy() for field in arm.state)
        branches = [
            inputs(schedule(PLANS[sign], unwind=True)[0], MOTOR, 240)[:end]
            for sign, end in ((1, 540), (-1, 504))
        ]
        expected = [arm.fork().advance(f, 4) for f in branches]
        self.assertTrue(all(np.any(loads > 0) for _, loads in expected))
        for order in ((0, 1), (1, 0)):
            results = arm.predict_many([branches[i] for i in order], stride=4)
            for index, (poses, loads) in zip(order, results, strict=True):
                np.testing.assert_array_equal(poses, expected[index][0])
                np.testing.assert_array_equal(loads, expected[index][1])
        for field, initial in zip(arm.state, start, strict=True):
            np.testing.assert_array_equal(field, initial)
        self.assertEqual(arm.predict_many([]), [])
        with self.assertRaises(ValueError):
            arm.predict_many([branches[0], np.full((4, 6), np.nan)])

    def test_curved_fork_replays_across_graph_boundaries(self):
        arm = Arm(case())
        arm.reset_curved(np.full((19, 3), 0.001))
        commands = np.linspace(0, 1, 99)[:, None] * np.arange(6)
        expected = arm.fork().advance(commands)
        arm.advance(commands[:33])
        with ThreadPoolExecutor(2) as pool:
            futures = [pool.submit(arm.fork().advance, commands[33:]) for _ in range(2)]
            for future in futures:
                for actual, full in zip(future.result(), expected, strict=True):
                    np.testing.assert_allclose(actual, full[33:], atol=1e-7)

    def test_rest_requires_idle_motion_and_clearance(self):
        arm = Arm(case())
        sim = rollout(arm, idle(1))
        self.assertGreater(rest_info(sim, arm.hz)["gap_mm"], 5)
        for key, value in (
            ("steps", 1),
            ("forces_n", 1),
            ("gap_mm", 2),
            ("normal_n", 1),
            ("separation_mm", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = {**sim, key: sim[key].copy()}
                bad[key][-1] = value
                rest_info(bad, arm.hz)
        sim["poses"][-20, -1, 0] += 0.004
        with self.assertRaisesRegex(ValueError, "moving"):
            rest_info(sim, arm.hz)
        with self.assertRaises(ValueError):
            pulse(100, 90, 1)

    def test_plan_and_stream_two_grabs(self):
        target = case()
        arm = Arm(target)
        first = Move(-1, PLANS[-1])
        history = np.vstack((WAIT, first.commands(), WAIT))
        prior = rollout(arm, history)
        info = rest_info(prior, arm.hz)
        self.assertGreater(np.linalg.norm(info["markers_mm"][-1][:2]), 50)
        before = tuple(x.copy() for x in arm.state)
        failed = rollout(arm.fork(), Move(1, PLANS[1]).commands())
        self.assertFalse(assess(target, failed, arm.hz, 1)["success"])
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertIsNone(solve([arm], info, 1, pool, rounds=0))
            solution = solve([arm], info, 1, pool)
        for field, expected in zip(arm.state, before, strict=True):
            np.testing.assert_array_equal(field, expected)
        self.assertIsNotNone(solution)
        second = Move(**solution["move"])
        self.assertIsNotNone(second.clear)
        sim = rollout(arm, second.commands())
        self.assertTrue(assess(target, sim, arm.hz, 1)["success"])
        self.assertFalse(assess(target, sim, arm.hz, -1)["success"])
        events, full = replay(target, [dict(move=asdict(first)), solution])
        a, b = events[1]["start"], events[1]["stop"]
        self.assertEqual(progress(dict(events=events), a + 1)[-1], "Move clear")
        self.assertEqual(progress(dict(events=events), b + 1)[-1], "Released")
        np.testing.assert_array_equal(sim["poses"], full["poses"][4 * a : 4 * b])
        robot = ContactArm(target)
        motor = Plant(robot, MOTOR, MAPPING)
        robot.reset()
        motor.reset()
        for i, steps in enumerate(full["steps"]):
            motor.advance(i / FPS, steps)
            np.testing.assert_allclose(
                robot.ends, full["poses"][4 * i + 3], atol=1e-10, rtol=0
            )

        if find_spec("gymnasium"):
            from gym_env import CylinderGraspEnv

            env = CylinderGraspEnv(target, unwind=True)
            obs, meta = env.reset(
                options=dict(
                    history_steps=history.astype(int), clear=second.clear, winding=1
                )
            )
            self.assertEqual(meta["rest"], info)
            self.assertTrue(meta["clear"]["entry_clear"])
            np.testing.assert_allclose(
                obs[17:20], full["poses"][events[1]["grip"] * 4 - 1, -1, :3], atol=1e-7
            )
            for action in encode(second.vectors):
                _, _, _, _, stats = env.step(action)
            self.assertTrue(stats["is_success"])
            np.testing.assert_array_equal(
                env.segments[-1]["poses"][-1], sim["poses"][-1]
            )
            env.reset(options=dict(winding=-1))
            for action in encode(PLANS[1]):
                _, _, _, _, stats = env.step(action)
            self.assertFalse(stats["is_success"])
