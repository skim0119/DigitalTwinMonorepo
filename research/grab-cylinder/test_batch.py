import unittest
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from batch import K, execute, outcome, track
from goals import (
    BASE,
    DEFAULTS,
    HZ,
    WARM,
    Goal,
    approach,
    forces,
    measure,
    plan,
    release,
    trace,
)
from opposite import PLANS, case
from plant import Arm, COEFFICIENTS, LENGTHS
from policy import MOTOR, inputs


class BatchTest(unittest.TestCase):
    def setUp(self):
        v = PLANS[-1][:3]
        self.grab = approach(v)
        self.recover = release(v[-1], [45, 215, 1])
        self.steps = np.vstack((WARM, self.grab, self.recover))

    def test_continuous_motor_queue(self):
        history = np.vstack((WARM, self.grab))
        f = inputs(self.steps, MOTOR, HZ)
        np.testing.assert_array_equal(
            forces(self.recover, history), f[len(history) * K :]
        )
        measured = track(self.steps, np.random.default_rng(7), noise=0)
        np.testing.assert_array_equal(measured["issued_steps"], self.steps)
        np.testing.assert_array_equal(measured["applied_n"], f)
        np.testing.assert_allclose(f[-HZ // 2 :], BASE)

    def test_force_feedback(self):
        target = inputs(self.steps, MOTOR, HZ)

        def run(enabled):
            return track(self.steps, np.random.default_rng(31), feedback=enabled)[
                "applied_n"
            ]

        self.assertLess(
            np.linalg.norm(run(True) - target), np.linalg.norm(run(False) - target)
        )

    def test_directed_angle(self):
        target = case()
        for deg in (0, 45, 90, 135, 180):
            with self.subTest(deg=deg):
                a = np.radians(deg)
                tangent = target.rotation.apply([np.sin(a), 0, np.cos(a)])
                points = np.cumsum(LENGTHS)[:, None] * tangent
                sim = dict(
                    poses=points[None, ...],
                    active=np.ones((1, len(points)), bool),
                    axial_mm=np.zeros((1, len(points))),
                    turn_deg=np.array([200]),
                )
                report = measure(target, sim, Goal(1, 0, deg), 1)
                self.assertAlmostEqual(report["angle_deg"], deg, places=4)
                self.assertTrue(report["matched"])
                backwards = measure(target, sim, Goal(1, 0, 180 - deg), 1)
                self.assertEqual(backwards["matched"], deg == 90)
        for bad in (-1, 181):
            with self.assertRaises(ValueError):
                Goal(1, 0, bad)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_nominal_and_noisy_execution(self):
        target = case()
        with ThreadPoolExecutor(4) as pool:
            steps, trials = plan(target, DEFAULTS[:1], pool)
        ref = trace(Arm(target), inputs(steps, MOTOR, HZ))
        nominal = outcome(target, ref, trials[0], DEFAULTS[0])
        self.assertTrue(nominal["success"])
        sim, ctrl, reports, actual = execute(target, steps, DEFAULTS[:1], trials, 23)
        self.assertTrue(reports[0]["rest"]["ready"])
        self.assertFalse(np.array_equal(sim["poses"], ref["poses"]))
        self.assertEqual(ctrl["measured_n"].shape, steps.shape)
        self.assertFalse(outcome(actual, sim, trials[0], Goal(-1, -40, 72))["matched"])
        self.assertFalse(outcome(actual, sim, trials[0], Goal(1, 42, 72))["wrapped"])
        no_contact = measure(actual, sim, DEFAULTS[0], HZ)
        self.assertIsNone(no_contact["angle_deg"])
        self.assertFalse(no_contact["matched"])
