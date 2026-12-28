"""R2 clip geometry and preflight. No CAD package or physical devices needed."""

from copy import deepcopy
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

import collect_rig
import marker_mount as mount
from marker_plan import cover, guide, instructions, solve
from plant import LENGTHS
import rig
from rig_plan import fixture
from test_rig import make_job


class MarkerTests(unittest.TestCase):
    def setUp(self):
        self.job = make_job()
        cfg, state = fixture()
        cfg.update(mount.profile(), goals=self.job["config"]["goals"], rounds=1)
        self.cfg = cfg
        for k, i in cfg["marker_links"].items():
            state["bodies"][k] = [0, 0, -mount.DESIGNS[i][0] / 1000, 0, 0, 0, 1]
        state["updating"] = list(state["bodies"])
        self.geom = rig.geometry(state["bodies"], cfg)
        self.job.update(snapshot=state, config=cfg, geometry=self.geom)
        self.poses = np.zeros((3, 20, 7))
        self.poses[:, :, 2] = -LENGTHS.cumsum()
        self.poses[:, :, 6] = 1

    def test_batch_keeps_measured_mounts_when_all_predictions_fail(self):
        import rig_plan as rp

        table = np.asarray(self.job["targets"])
        timeline = np.vstack([rp.WARM, table / rp.MOTOR["force_kgf_per_step"]])
        trial = {key: self.job["trials"][0][key] + len(rp.WARM)
                 for key in ("start", "hold", "release", "stop")}
        sim = dict(poses=np.zeros_like(self.poses), gap_mm=np.array([-1]),
                   separation_mm=np.array([-1]))
        report = dict(admissible=False, rest=dict(ready=False))
        with patch.object(rp, "Arm"), patch.object(rp, "trace", return_value=sim), \
             patch.object(rp, "plan", return_value=(timeline, [trial])), \
             patch.object(rp.Program, "check_route", side_effect=ValueError("Blocked route")), \
             patch.object(rp, "outcome", return_value=report), \
             patch.object(rp, "compare", return_value=np.zeros((1, 1))), \
             patch("marker_plan.solve", return_value={"blocked":"arm_tip"}):
            job, _ = rp.prepare(self.cfg, self.job["snapshot"])
        np.testing.assert_allclose(rig.validate(job), table)
        self.assertNotIn("min_ball_spacing_mm", job)
        for message in ("contact", "differs", "Blocked route", "release", "overlap", "clip"):
            self.assertIn(message, trial["path_note"])
        for name, (front, up) in self.geom["clip_axes"].items():
            target = job["geometry"]["clip_targets"][name]
            self.assertEqual((target["front"], target["up"]), (front, up))

    def test_geometry_and_partial_visibility(self):
        for offset in (0, 1, 1.5):
            shapes = []
            for k, i in self.cfg["marker_links"].items():
                np.testing.assert_allclose(
                    self.geom["markers_mm"][k], [0, 0, -1000 * sum(LENGTHS[: i + 1])]
                )
                tips, axes = mount.pegs(i)
                p = tips + offset * axes
                shapes.append(p)
                self.assertGreater(pdist(p).min(), 15)
                if i == 18:
                    self.assertGreater(pdist(p).min(), 22)
                    np.testing.assert_allclose(
                        np.linalg.norm(p[:3], axis=1), 38 + offset
                    )
                self.assertTrue((p[:, 0] > 0).all())
                for tri in combinations(p, 3):
                    self.assertGreater(np.diff(np.sort(pdist(tri))).min(), 1)
            self.assertGreater(mount.signatures(shapes), 3)

    def test_center_and_directed_normal_with_one_ball_hidden(self):
        rot = Rotation.from_euler("xyz", [154, -22, 60], degrees=True)
        center = np.array([130.0, -28.0, 75.0])
        for i in mount.DESIGNS:
            for offset in (1, 1.5):
                pegs, axes = mount.pegs(i)
                balls = rot.apply(pegs + offset * axes) + center
                for tri in combinations(balls[::-1], 3):
                    pose = mount.locate(i, tri, offset)
                    np.testing.assert_allclose(pose["center_mm"], center, atol=1e-9)
                    np.testing.assert_allclose(pose["normal"], rot.apply([0, 0, 1]))
                    np.testing.assert_allclose(pose["front"], rot.apply([1, 0, 0]))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            mount.locate(18, np.zeros((3, 3)))

    def test_original_tip_profile(self):
        del self.cfg["marker_clip"]["tip"]
        result = solve(self.poses, self.geom, self.cfg)
        self.assertAlmostEqual(result["min_ball_spacing_mm"], 17.72, places=1)
        pegs, axes = mount.pegs(18, "original")
        balls = pegs + 1.5 * axes
        pose = mount.locate(18, balls, tip="original")
        np.testing.assert_allclose(pose["center_mm"], 0, atol=1e-9)
        with self.assertRaisesRegex(ValueError, "poor or ambiguous"):
            mount.locate(18, balls)
        self.cfg["marker_clip"]["tip"] = "unknown"
        with self.assertRaisesRegex(ValueError, "tip"):
            rig.check_config(self.cfg)

    def test_ring_dimensions_by_station(self):
        for i, diameter, width in (
            (2, 32.25, 2.15),
            (6, 26.26, 1.85),
            (10, 21.24, 1.60),
            (18, 13.87, 1.85),
        ):
            inner, outer, _ = mount.section(i)
            self.assertAlmostEqual(2 * inner, diameter)
            self.assertAlmostEqual(outer - inner, width)
        inner, outer, _ = mount.section(2)
        self.assertAlmostEqual((inner + outer) / 2, 17.20)
        self.assertAlmostEqual(mount.rim_bounds(2, inner, outer)[1], 18.765)
        np.testing.assert_allclose(
            mount.rim_height(18, np.array([6.935, 7.55, 7.87, 8.19, 8.785])),
            [1.44, 1.44, 1.76, 2.08, 2.08],
        )

    def test_snap_jaws_and_seated_clearance_envelope(self):
        for i in mount.DESIGNS:
            inner, outer, seat = mount.section(i)
            distance, angle, radius = mount.jaw(i, outer)
            # The throat captures more of the link than the previous
            # 104-degree half arc, even before its corner fillet.
            throat = distance * np.sin(angle) - radius
            self.assertLess(throat, inner * np.sin(np.deg2rad(104)))
            land = inner + mount.JAWS[i].interference
            self.assertGreater(throat, 0.88 * land)
            self.assertLess(distance - radius, inner)
            cloud = cover(i, self.cfg["marker_clip"])
            rays = np.linspace(0, 2 * np.pi, 72, endpoint=False)
            circle = np.array([np.cos(rays), np.sin(rays)]).T * radius
            for sign in (-1, 1):
                a = sign * (angle + np.deg2rad(rig.CLIP_TOLERANCE))
                for d in (distance, land + radius):
                    xy = circle + d * np.array([np.cos(a), np.sin(a)])
                    heights = mount.rim_height(i, np.linalg.norm(xy, axis=1))
                    for z in (0, heights):
                        top = seat - mount.THICK / 2 + np.asarray(z).reshape(-1, 1)
                        dz = top - cloud[:, 2]
                        diff = xy[:, None, :] - cloud[:, :2]
                        dist2 = np.sum(diff**2, axis=2) + dz**2
                        self.assertTrue(np.any(dist2 <= cloud[:, 3] ** 2, axis=1).all())

    def test_mid_motion_only_obstruction(self):
        self.assertIn("mounts", solve(self.poses, self.geom, self.cfg))
        self.cfg["cylinder"] = "arm_cyl_30mm"
        # Only the middle frame places the thick link's seat inside the cylinder.
        self.poses[1, 2, :3] = np.array(self.geom["center_mm"]) / 1000
        self.assertIn("arm_L1", solve(self.poses, self.geom, self.cfg)["blocked"])
        with self.assertRaises(ValueError):
            solve(self.poses[:0], self.geom, self.cfg)

    def test_clip_guard_beyond_the_r20_faces(self):
        self.cfg.update(
            cylinder="arm_cyl_r20", length_mm=180, r20_side_z_mm=-61, r20_tip_offset_mm=8
        )
        self.geom.update(axis=[0, 0, 1], center_mm=[0, 0, -400])
        self.assertIn("mounts", solve(self.poses, self.geom, self.cfg))
        # Identical axial clearance behind the mounting end is forbidden.
        self.geom.update(center_mm=[0, 0, 140])
        self.assertIn("blocked", solve(self.poses, self.geom, self.cfg))

    def test_unordered_balls_in_arbitrary_body_frames(self):
        rot = Rotation.from_euler("xyz", [64, 55, 22], degrees=True)
        shift = np.array([18.0, -30.0, 6.0])
        bodies = deepcopy(self.job["snapshot"]["bodies"])
        observations = {}
        for name, i in self.cfg["marker_links"].items():
            pegs, dirs = mount.pegs(i)
            observations[name] = rot.apply(pegs + dirs * 1.5)[[3, 1, 0, 2]] + shift
            pos = np.array(bodies[name][:3]) - rot.inv().apply(shift) / 1000
            bodies[name] = [*pos, *rot.inv().as_quat()]
        self.cfg.update(mount.register(observations, 1.5))
        rig.check_config(self.cfg)
        recovered = rig.geometry(bodies, self.cfg)
        for key in ("markers_mm", "clip_axes"):
            for name, row in self.geom[key].items():
                np.testing.assert_allclose(recovered[key][name], row, atol=1e-9)
        observations["arm_L1"] = observations["arm_L3"]
        with self.assertRaisesRegex(ValueError, "poor or ambiguous"):
            mount.register(observations, 1.5)

    def test_clock_sign_and_pi_gate(self):
        with self.assertRaisesRegex(ValueError, "Missing marker"):
            rig.validate(self.job)
        result = solve(self.poses, self.geom, self.cfg)
        self.geom["clip_targets"] = result["mounts"]
        self.job["min_ball_spacing_mm"] = result["min_ball_spacing_mm"]
        self.assertAlmostEqual(result["min_ball_spacing_mm"], 18.56, places=1)
        rig.validate(self.job)
        rig.validate(dict(self.job, min_ball_spacing_mm=1.0))
        rig.consistent(self.geom, self.geom, opening=True)
        adjusted = deepcopy(self.job["snapshot"]["bodies"])
        adjusted["arm_L1"][3:] = (
            Rotation.from_euler("z", 30, degrees=True).as_quat().tolist()
        )
        actual = rig.geometry(adjusted, self.cfg)
        row = next(instructions(self.geom, actual))
        self.assertEqual((row[2], row[-1]), ("12:00", "30.0° CW"))
        with self.assertRaisesRegex(ValueError, "arm_L1 clip"):
            rig.consistent(actual, self.geom, opening=True)
        self.geom["clip_targets"]["arm_L1"].update(angle_deg=90, front=[0, 1, 0])
        row = next(instructions(self.geom, actual))
        self.assertEqual((row[2], row[-1]), ("9:00", "60.0° CCW"))

    def test_live_rechecks_before_recording(self):
        from types import SimpleNamespace
        from planner_web import Planner

        with (
            TemporaryDirectory() as tmp,
            patch.object(collect_rig, "DATA", Path(tmp)),
            patch.object(collect_rig, "snapshot", return_value=self.job["snapshot"]),
            patch.object(collect_rig, "load", return_value=self.cfg),
            patch.object(collect_rig, "plan_snapshot", return_value=self.job) as plan,
            patch.object(collect_rig, "check_clips", side_effect=ValueError("misaligned")),
            patch.object(collect_rig, "collect") as collect,
        ):
            self.cfg["goals"].append([1, 28, 58])
            self.geom["clip_targets"] = {}
            self.job.update(posture_distance_mm=[[0]], ramp_scale=1)
            folder = collect_rig.DATA / "plans" / self.job["session"]
            folder.mkdir(parents=True)
            np.savez(folder / "prediction.npz", poses=self.poses)
            ui = Planner(SimpleNamespace(live=True, profile=collect_rig.DEFAULT, workers=1), collect_rig)
            state = ui.refresh()
            data = dict(revision=state["revision"], goals=state["goals"],
                        group=-1, speed=1, rounds=1)
            batch = ui.dispatch("/plan", data)
            self.assertEqual(len(plan.call_args.args[0]["goals"]), 1)
            self.assertEqual(len(self.cfg["goals"]), 2)
            self.assertEqual(ui.guide_path(), folder / "markers.svg")
            ui.checked = True
            with self.assertRaisesRegex(ValueError, "misaligned"):
                ui.dispatch("/run", dict(data, session=batch["session"], confirm=True))
            collect.assert_not_called()

    def test_fixed_motor_clock_and_dot_ids(self):
        result = solve(self.poses, self.geom, self.cfg)
        self.geom["clip_targets"] = result["mounts"]
        self.job["min_ball_spacing_mm"] = result["min_ball_spacing_mm"]
        # The link is twisted relative to the base. Its local zero points right.
        row = self.geom["clip_targets"]["arm_L1"]
        row.update(angle_deg=0, front=[0, -0.8, 0.6], up=[0, 0.6, 0.8])
        self.geom["clip_axes"]["arm_L1"] = [[1, 0, 0], row["up"]]
        first = next(instructions(self.geom, self.geom))
        self.assertEqual((first[2], first[-1]), ("3:00", "90.0° CW"))
        with TemporaryDirectory() as tmp, patch("builtins.print"):
            self.assertFalse(guide(self.job, Path(tmp), self.geom))
            svg = ElementTree.parse(Path(tmp) / "markers.svg")
            labels = list(svg.getroot().itertext())
            self.assertIn("Top view · Motor 0 at 12 o’clock", labels)
            self.assertIn("3:00", labels)
            for dots, link in enumerate((3, 7, 11, 19), 1):
                self.assertIn(
                    f"Link {link:02d} · {dots} dot" + ("s" if dots > 1 else ""), labels
                )
        row.update(front=[0, 0, 1], up=[0, 1, 0])
        self.assertEqual(next(instructions(self.geom, self.geom))[2], "Vertical")

    def test_pair_clearance_includes_ball_separation(self):
        from marker_plan import native

        solve(self.poses, self.geom, self.cfg)
        a = np.array([[0.0, 0.0, 0.0, 1.5]])
        p = self.poses.copy()
        p[:, 6] = p[:, 2]
        p[:, 6, 0] = 0.025

        def check():
            return native().mount_pair(
                p.ctypes.data, len(p), 2, a.ctypes.data, 1, 6, a.ctypes.data, 1, 0.5
            )

        self.assertTrue(check())
        p[1, 6, 0] = 0.014
        self.assertFalse(check())
