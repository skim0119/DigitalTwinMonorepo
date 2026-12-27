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

    def test_point_spacing_uses_all_registered_balls_in_arm_coordinates(self):
        cfg = dict(rig.profile(), marker_links={"arm_tip": 19}, point_tip=True)
        cfg.update(r20.registration(self.points, 8))
        bodies = dict(
            arm_base=[0, 0, 0, 0, 0, 0, 1],
            arm_cyl_r20=[0.1, 0, -0.2, 0, 0, 2**-0.5, 2**-0.5],
            arm_tip=[0.1, 0, -0.15],
        )
        geom = rig.geometry(bodies, cfg)
        markers = geom["r20_balls_mm"]
        tip = geom["markers_mm"]["arm_tip"]
        self.assertAlmostEqual(rig.point_spacing(tip, markers), 56)
        self.assertAlmostEqual(rig.check_point_path([tip], geom), 56)
        for xyz in ([0.1, 0, -0.122], [0.1, 0.027, -0.225], [0.1, -0.027, -0.225]):
            actual = rig.geometry(dict(bodies, arm_tip=xyz), cfg)
            close = actual["markers_mm"]["arm_tip"]
            self.assertAlmostEqual(rig.point_spacing(close, markers), 28)
            rig.consistent(actual, geom)
            self.assertAlmostEqual(rig.check_point_path([tip, close, tip], geom), 28)

    def test_check_both_current_and_initial_marker_positions(self):
        geom = dict(
            center_mm=[0, 0, 0],
            axis=[0, 0, 1],
            markers_mm={"arm_tip": [0, 0, 67]},
            r20_balls_mm=self.points,
        )
        shifted = dict(geom, r20_balls_mm=[[0, 0, 108], *self.points[1:]])
        rig.consistent(shifted, shifted)
        for actual, reference in ((geom, shifted), (shifted, geom)):
            rig.consistent(actual, reference)
        self.assertAlmostEqual(rig.check_point_path([[0, 0, 57]], geom), 49)
        self.assertEqual(rig.check_point_path([[0, 0, 66]], geom), 40)
        self.assertEqual(rig.spacing_penalty(55), 0)
        self.assertEqual(rig.spacing_penalty(80), 0)
        self.assertGreater(rig.spacing_penalty(49), 0)
        self.assertGreater(rig.spacing_penalty(40), rig.spacing_penalty(49))
        self.assertAlmostEqual(rig.check_point_path([[0, 0, 81.4]], geom), 24.6)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            rig.check_point_path([[0, np.nan, 0]], geom)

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
        rig.check_config(cfg)
        cfg["goals"] = [[1, 80, 90]]
        rig.check_config(cfg)
        cfg["goals"] = [[1, 90, 90]]
        with self.assertRaisesRegex(ValueError, "beyond cylinder ends"):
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

    def test_single_tip_band_allows_a_clear_pass_but_protects_post(self):
        cfg = r20.registration(self.points, 8)
        geom = dict(center_mm=[75, 24, -94], axis=[0, 0, 1])
        path = np.zeros((1, 15, 3))
        path[0, :, 0] = np.arange(1, 16) * 0.010
        radii = np.full(15, 0.005)
        with self.assertRaisesRegex(ValueError, "tip marker exclusion"):
            r20.check_path(path, geom, cfg, radii)
        cfg["point_tip"] = True
        margins = {}
        r20.check_path(path, geom, cfg, radii, margins=margins)
        self.assertLess(margins["tip band"], 0)
        self.assertAlmostEqual(margins["tip marker"], 5)
        for y in (0, 18, 19):
            with self.assertRaisesRegex(ValueError, "marker or post"):
                r20.check_path(path, dict(geom, center_mm=[75, y, -94]), cfg, radii)
        with self.assertRaisesRegex(ValueError, "mount exclusion"):
            r20.check_path(path, dict(geom, center_mm=[75, 0, 60]), cfg, radii)

    def test_post_between_samples_is_protected(self):
        start = np.array([[[0, -25, 94]], [[0, 25, 94]]])
        end = start + [20, 0, 0]
        gap = r20.tip_clearance(
            start, end, np.array([0, 0, 1]), r20.registration(self.points, 8), 5
        )
        self.assertLess(gap, 0)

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
