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
