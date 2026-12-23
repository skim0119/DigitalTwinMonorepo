import unittest
from dataclasses import replace

import numpy as np
from target import sample
from plant import Arm, COEFFICIENTS, GUIDES, LENGTHS, PROFILE, TRANSMISSION
from policy import (
    DEMO,
    SLOW,
    PROFILE_DEMO,
    MOTOR,
    MAPPING,
    FPS,
    run,
    summary,
    passed,
    schedule,
)
from show import ContactArm
from instrumentation import Plant
from simulation import build_simulation
from spirob.config import load_config
from spirob.paths import CONFIGS


class CylinderTest(unittest.TestCase):
    def test_sampling(self):
        target = sample(47)
        self.assertEqual(target.position_mm, (42.76, 51.56, -87.93))
        self.assertEqual(target.radius_mm, 17.25)
        self.assertEqual(target.height_mm, 122.21)
        self.assertEqual(target.rotation_deg, (63.94, 0, 64.86))

    def test_reject_unrealizable_command(self):
        with self.assertRaises(ValueError):
            schedule(DEMO * [[8, 1]])

    @unittest.skipUnless(COEFFICIENTS.exists(), "Private VFP fit unavailable")
    def test_frozen_law(self):
        arm = Arm(sample(47), stiffness=0, dynamic=False)
        ref = build_simulation(load_config(CONFIGS / "vfp.json"))
        values = np.zeros((5, 6))
        values[1:, 1] = [3, 7, 25, 0]
        values[1:, 0] = [4, 1, 10, 0]
        for start, end in zip(values, values[1:]):
            ref.integrate(end[GUIDES], 0.5)
            p, _ = arm.advance(np.linspace(start, end, 121)[1:])
            np.testing.assert_allclose(p[-1], ref.ends, atol=2e-11, rtol=0)

    @unittest.skipUnless(COEFFICIENTS.exists(), "Private VFP fit unavailable")
    def test_dynamic_hold_release_and_refinement(self):
        target = sample(47)
        for hz in [240, 480]:
            s = run(target, DEMO, hz=hz)
            info = summary(s)
            self.assertTrue(passed(info), info)
            self.assertEqual(info["sustained_links"], [8, 11, 20])
            segments = np.diff(
                s["poses"][:, :, :3], prepend=np.zeros((len(s["t"]), 1, 3)), axis=1
            )
            self.assertLess(
                np.max(abs(np.linalg.norm(segments, axis=2) - LENGTHS)), 1.0e-12
            )
        for scene, stiffness in [
            (target, 0.0),
            (replace(target, height_mm=12), 20000.0),
            (replace(target, position_mm=(300, 0, 0)), 20000.0),
        ]:
            self.assertFalse(passed(summary(run(scene, DEMO, stiffness=stiffness))))

    @unittest.skipUnless(COEFFICIENTS.exists(), "Private VFP fit unavailable")
    def test_slow_and_overdamped(self):
        for inertia in (False, True):
            self.assertTrue(
                passed(
                    summary(
                        run(sample(47), SLOW, slow=True, dynamic=inertia), slow=True
                    )
                )
            )

    @unittest.skipUnless(
        all(p.exists() for p in (COEFFICIENTS, PROFILE, TRANSMISSION)),
        "Private L2 sensitivity fits unavailable",
    )
    def test_active_open(self):
        self.assertFalse(summary(run(sample(47), DEMO, fit="profile"))["released"])
        self.assertTrue(passed(summary(run(sample(47), PROFILE_DEMO, fit="profile"))))

    @unittest.skipUnless(COEFFICIENTS.exists(), "Private VFP fit unavailable")
    def test_live_steps(self):
        target = sample(47)
        s = run(target, DEMO)
        robot = ContactArm(target)
        plant = Plant(robot, MOTOR, MAPPING)
        for frame, steps in enumerate(s["steps"]):
            plant.advance(frame / FPS, steps)
            k = 4 * frame + 3
            np.testing.assert_allclose(robot.ends, s["poses"][k], atol=1.0e-8)
            np.testing.assert_allclose(robot.normal, s["normal_n"][k], atol=1.0e-6)
        robot.reset()
        self.assertFalse(robot.normal.any())
        self.assertEqual(robot.frame, 0)
