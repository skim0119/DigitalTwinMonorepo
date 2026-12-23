import importlib.util
import unittest

import numpy as np
from collect import choose_examples, propose
from plant import COEFFICIENTS
from opposite import PLANS, case, verify
from policy import DEMO, FPS, MOTOR, MAPPING, run
from show import ContactArm
from instrumentation import Plant
from repertoire import Repertoire
from target import sample
from task import decode, encode, evaluate, observation, transitions


class DataTest(unittest.TestCase):
    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_opposite_wraps(self):
        target = case()
        robot = ContactArm(target)
        motor = Plant(robot, MOTOR, MAPPING)
        for sign, plan in PLANS.items():
            action = encode(plan)
            sim, checks = verify(target, sign, action)
            hold = (sim["t"] > 2.4) & (sim["t"] <= 3.4)
            self.assertTrue(np.all(sign * sim["turn_deg"][hold] > 180))
            self.assertTrue(all(c["released"] for c in checks))
            robot.reset()
            motor.reset()
            for i, steps in enumerate(sim["steps"]):
                motor.advance(i / FPS, steps)
                np.testing.assert_allclose(
                    robot.ends, sim["poses"][4 * i + 3], atol=1e-10, rtol=0
                )
                np.testing.assert_allclose(
                    robot.normal, sim["normal_n"][4 * i + 3], atol=1e-8, rtol=0
                )
            if importlib.util.find_spec("gymnasium"):
                from gym_env import CylinderGraspEnv

                env = CylinderGraspEnv(target, unwind=True)
                env.reset()
                for a in action:
                    _, _, _, _, info = env.step(a)
                self.assertEqual(info["winding"], sign)
                self.assertTrue(info["is_success"])

    def test_actions_represent_commands(self):
        np.testing.assert_allclose(decode(encode(DEMO))[:3], DEMO, atol=1e-5)
        a = propose(np.random.default_rng(2), sample(47), [DEMO], 25)
        self.assertEqual(np.shape(a), (25, 4, 2))
        self.assertLessEqual(np.abs(a).max(), 1)
        self.assertEqual(choose_examples([]), [])

    def test_sampling_preserves_rare_zone(self):
        rep = Repertoire.__new__(Repertoire)
        rep.data = dict(
            observations=np.zeros((100, 5, 36)),
            success=np.ones(100, bool),
            zone=np.r_[np.zeros(99, int), 2],
            guide=np.ones(100, int),
            elite=np.arange(100) == 99,
        )
        rng = np.random.default_rng(5)
        data = rep.sample(rng, 500, elite=False)
        self.assertTrue(200 < np.sum(data["zone"] == 2) < 300)
        self.assertTrue((rep.sample(rng, 8)["id"] == 99).all())
        self.assertTrue((data["observations"][:, :, -9:].sum(axis=2) == 2).all())
        with self.assertRaises(ValueError):
            rep.sample(rng, 1, goal=1)

    @unittest.skipUnless(
        COEFFICIENTS.exists() and importlib.util.find_spec("gymnasium"),
        "Requires VFP and Gymnasium",
    )
    def test_gym_and_offline_match(self):
        from gym_env import CylinderGraspEnv
        from gymnasium.utils.env_checker import check_env
        from gymnasium.error import ResetNeeded

        env = CylinderGraspEnv()
        check_env(env, skip_render_check=True)
        rng = np.random.default_rng(49)
        for actions in [
            encode(DEMO),
            rng.uniform(-1, 1, (4, 2)).astype("f"),
            np.zeros((4, 2), "f"),
        ]:
            initial, _ = env.reset()
            states, rewards = [initial], []
            for i, a in enumerate(actions):
                obs, r, done, trunc, info = env.step(a)
                self.assertEqual(done, i == 3)
                self.assertFalse(trunc)
                states.append(obs)
                rewards.append(r)
            sim = run(env.target, decode(actions))
            stats = evaluate(env.target, sim)
            expected, rs = transitions(env.target, sim, stats)
            np.testing.assert_allclose(states, expected, atol=1e-7)
            np.testing.assert_allclose(rewards, rs, atol=1e-7)
            self.assertEqual(info["is_success"], stats["success"])
            with self.assertRaises(ResetNeeded):
                env.step(actions[0])
        for goal, guide, match in [(0, 2, True), (0, 5, False), (2, 2, False)]:
            state, _ = env.reset(options=dict(goal=goal, guide=guide))
            np.testing.assert_array_equal(
                state, observation(env.target, 0, goal=goal, guide=guide)
            )
            for action in encode(DEMO):
                _, r, _, _, info = env.step(action)
            self.assertEqual(info["zone"], 0)
            self.assertEqual(info["is_success"], match)
            self.assertEqual(r, float(match))
