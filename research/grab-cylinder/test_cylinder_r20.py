import unittest
from itertools import permutations

import numpy as np

import cylinder_r20 as r20
import rig


class TestR20(unittest.TestCase):
    points = [[0, 0, 106], [-27, 0, -53], [27, 0, -53]]

    def test_unknown_order_and_clutter(self):
        for pts in permutations(self.points):
            cfg = r20.registration([*pts, [300, 0, 0]], 8)
            self.assertEqual(cfg["center_in_body_mm"], [0, 0, 8])
            self.assertEqual(cfg["axis_in_body"], [0, 0, 1])
            self.assertEqual(cfg["r20_side_z_mm"], -61)
            self.assertEqual(rig.radius(cfg["cylinder"]), 20)
            self.assertEqual(rig.radius("arm_cyl_30mm"), 30)

    def test_missing_or_ambiguous(self):
        for pts in (self.points[:2], self.points + [self.points[0]]):
            with self.assertRaises(ValueError):
                r20.identify(pts)

    def test_keep_out_during_transit(self):
        cfg = r20.registration(self.points, 8)
        geom = dict(center_mm=[0, 0, 0], axis=[0, 0, 1])
        poses = np.zeros((3, 2, 7))
        radii = np.array([0.005, 0.004])
        r20.check_path(poses, geom, cfg, radii)
        for z in (-0.061, 0.098):
            poses[1, 1, 2] = z
            with self.assertRaisesRegex(ValueError, "exclusion"):
                r20.check_path(poses, geom, cfg, radii)

    def test_goal_at_side_markers(self):
        cfg = rig.profile()
        cfg.update(r20.registration(self.points, 8))
        cfg.update(target_limit_kgf=0.2, trip_kgf=0.3, slew_kgf_s=1)
        rig.check_config(cfg)
        cfg["goals"] = [[1, -60, 90]]
        with self.assertRaisesRegex(ValueError, "exclusion"):
            rig.check_config(cfg)

    def test_vertical_tip_up(self):
        cfg = dict(rig.profile(), marker_links={})
        cfg.update(r20.registration(self.points, 8))
        bodies = dict(
            arm_base=[0, 0, 0, 0, 0, 0, 1], arm_cyl_r20=[0.1, 0, -0.2, 0, 0, 0, 1]
        )
        self.assertEqual(rig.geometry(bodies, cfg)["axis"], [0, 0, 1])
        bodies[r20.NAME][3:] = [1, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, "single marker down"):
            rig.geometry(bodies, cfg)

    def test_end_passes_follow_the_markers(self):
        cfg = r20.registration(self.points, 8)
        radii = np.full(24, 0.005)
        points = np.zeros((1, 24, 3))
        points[0, 10:, 0] = np.arange(1, 15) * 0.01
        for axis in ([0, 0, 1], [0, 1, 0], [0, 0.6, 0.8]):

            def path(height, lateral=0):
                center = [75, 0, 0] - height * np.array(axis)
                geom = dict(center_mm=center, axis=axis)
                offset = lateral * np.cross(axis, [1, 0, 0]) * 0.001
                route = points + np.minimum(1, np.arange(1, 25) / 10)[:, None] * offset
                return r20.check_path(route, geom, cfg, radii)

            self.assertTrue(path(130)[0])
            self.assertFalse(path(0, 75)[0])
            with self.assertRaisesRegex(ValueError, "tip marker"):
                path(98)
            with self.assertRaisesRegex(ValueError, "mount exclusion"):
                path(-140)
            # Even a path missing the support by 75 mm cannot switch sides here.
            with self.assertRaisesRegex(ValueError, "around the mount"):
                path(-140, 75)

    def test_transit_between_samples(self):
        cfg = r20.registration(self.points, 8)
        geom = dict(center_mm=[100, 0, 0], axis=[0, 0, 1])
        poses = np.zeros((2, 24, 3))
        for frame, x in enumerate((0.08, 0.12)):
            poses[frame, :12] = np.linspace([0, 0, 0], [x, 0.08, 0], 12)
            poses[frame, 12:] = np.linspace([x, 0.08, -0.01], [x, 0.08, -0.12], 12)
        radii = np.full(24, 0.003)
        for pose in poses:
            r20.check_path(pose[None], geom, cfg, radii)
        with self.assertRaisesRegex(ValueError, "around the mount"):
            r20.check_path(poses, geom, cfg, radii)
