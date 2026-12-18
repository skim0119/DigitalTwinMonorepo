"""Exercise Newton scene and external load callbacks."""

import unittest

import numpy as np


class InjectionTests(unittest.TestCase):
    def test_scene_and_substep_body_loads(self):
        import warp as wp

        from scene import SceneObject
        from solvers.newton import SpiRob

        wp.set_device("cpu")
        calls = []

        def add_sphere(builder):
            return builder.add_shape_sphere(
                body=-1,
                radius=0.01,
                xform=wp.transform(wp.vec3(0.1, 0.1, 0.1), wp.quat_identity()),
            )

        def body_load(robot, state, dt):
            calls.append(dt)
            np.testing.assert_array_equal(state.body_f.numpy(), 0)
            np.testing.assert_array_equal(robot.control.joint_f.numpy(), 0)

        robot = SpiRob(
            scene_objects=[SceneObject("probe", add_sphere)],
            apply_body_loads=body_load,
            substeps=2,
        )
        self.assertIn("probe", robot.scene_handles)
        robot.advance_frame(np.ones(6))
        self.assertEqual(calls, [robot.dt] * 2)
