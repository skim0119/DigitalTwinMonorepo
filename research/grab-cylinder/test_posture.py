"""Offline unit and Newton checks for the terminal grasp study."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from plant import Arm, COEFFICIENTS
import posture as p
from rig_plan import scene


class PostureTest(unittest.TestCase):
    def test_goal_ranking(self):
        goal = p.goals.Goal(-1, 20, 75)
        base = dict(admissible=True, links=4, drift_mm=1, turn=200,
                    axial_mm=20, angle_deg=75)
        def score(**changes):
            return p.goal_rank(dict(base, **changes), goal)

        self.assertGreater(score(), score(angle_deg=90))
        self.assertGreater(score(), score(axial_mm=0))
        self.assertGreater(score(axial_mm=0), score(turn=-230))
        self.assertGreater(score(angle_deg=90), score(drift_mm=3))

    def setUp(self):
        self.target = scene(dict(cylinder="arm_cyl_20mm", length_mm=180),
                            dict(center_mm=[56, 0, -138], axis=[0, 0, 1]))

    def test_window_is_stricter_than_contact_alone(self):
        report = dict(admissible=True, links=3, drift_mm=2, turn=181)
        self.assertTrue(p.held(report))
        for key, value in (("admissible", False), ("links", 2), ("turn", 180),
                           ("turn", -215), ("drift_mm", 2.1)):
            self.assertFalse(p.held(dict(report, **{key: value})))

    def test_unload_bounds_and_plateaus(self):
        f = p.quantized(np.linspace(0, 65, 6))
        for sign in (-1, 0, 1):
            bias = sign * (f - f.mean()) / p.MAXIMUM * 0.55
            u = p.continuation(f, bias)
            self.assertEqual(u.shape, (1920, 6))
            self.assertGreaterEqual(u.min(), 0)
            self.assertLessEqual(u.max(), p.MAXIMUM + 1e-9)
            np.testing.assert_array_equal(u[-120:], 0)
            delta = np.diff(np.vstack((f, u)), axis=0)
            self.assertLessEqual(delta.max(), 1e-10)
            self.assertLessEqual(-delta.min() * p.HZ, p.POINT_SLEW * p.NEWTONS_PER_KGF)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_wrapped_seed_requires_tendon_load(self):
        arm = Arm(self.target, device="cpu")
        q = p.geometry(self.target, -1, 6, -0.12, 0)
        x, y, _ = q[10:18].mean(0)
        w = np.maximum(0, np.cos(np.arange(6) * np.pi / 3 - np.arctan2(x, -y)))
        load = p.quantized(p.MAXIMUM * w / w.max())
        start = p.seeded(arm, q)
        self.assertFalse(np.shares_memory(start.state[0], start.state[2]))
        loaded, free = p.evaluate(arm, [(start, load), (start, np.zeros(6))], -1, 256, 64, 1)
        self.assertGreater(loaded["turn"], 180)
        self.assertGreaterEqual(loaded["links"], 3)
        self.assertLess(free["turn"], 90)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_two_handed_seeds_have_straight_reference_and_independent_histories(self):
        arm = Arm(self.target, device="cpu")
        starts, commands = [], []
        for sign in (-1, 1):
            q = p.geometry(self.target, sign, 7, 0, 0)
            _, centers, ends = p.frames(Rotation.from_rotvec(q).as_matrix())
            np.testing.assert_allclose(np.linalg.norm(np.diff(ends, axis=0), axis=1), p.L[1:])
            theta = np.unwrap(np.arctan2(centers[:, 1], centers[:, 0] - 56))
            self.assertGreater(sign * (theta[-1] - theta[7]), np.pi)
            start = p.seeded(arm, q)
            np.testing.assert_array_equal(start.state[2], arm.state[2])
            np.testing.assert_allclose(start.state[3][:, 1], q, atol=1e-6)
            self.assertFalse(np.allclose(start.state[0], arm.state[0]))
            force = p.quantized(p.inverse_load(self.target, q, 7))
            starts.append(start)
            commands.append(np.tile(force, (64, 1)))
        expected = [a.fork().advance(f) for a, f in zip(starts, commands)]
        snapshots = [[field.copy() for field in a.state] for a in starts]
        for i, got in enumerate(arm.predict_from(starts, commands)):
            for result, ref in zip(got, expected[i]):
                np.testing.assert_array_equal(result, ref)
            for field, ref in zip(starts[i].state, snapshots[i]):
                np.testing.assert_array_equal(field, ref)
        with self.assertRaises(ValueError):
            arm.predict_from(starts, commands[:1])
        starts[1].hz = 480
        with self.assertRaises(ValueError):
            arm.predict_from(starts, commands)


if __name__ == "__main__":
    unittest.main()
