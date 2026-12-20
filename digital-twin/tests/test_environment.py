"""Exercise the editor and Newton colliders without opening a browser port."""
from concurrent.futures import Future
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

import numpy as np
import trimesh
import warp as wp

from environment import Asset, KINDS, colliders, load_scene, scene_data
from scene_cli import parse_request
from simulation import build_simulation
from spirob.config import load_config
from visualization.contact_overlay import touching
from visualization.environment_editor import EnvironmentEditor

CONFIGS = Path(__file__).resolve().parents[2] / "numeric-rigidlink" / "configs"


class EnvironmentTests(unittest.TestCase):
    def test_upload_round_trip(self):
        mesh = trimesh.creation.box(extents=[10, 25, 30]).apply_translation([100, 0, 0])
        for ext in ("stl", "obj"):
            data = mesh.export(file_type=ext)
            if isinstance(data, str):
                data = data.encode()
            item = Asset.upload("Mesh", "part." + ext, data)
            self.assertFalse(item.contact)
            self.assertFalse(colliders([item]))
            item = replace(item, mm_per_unit=2, contact=True, visible=False)
            restored, = load_scene(json.dumps(scene_data([item])).encode())
            self.assertEqual(item, restored)
            for proxy in ("Bounding box", "Convex hull"):
                shape = replace(restored, proxy=proxy).geometry(True)
                np.testing.assert_allclose(shape.extents, [.02, .05, .06])
                np.testing.assert_allclose(shape.bounds.mean(axis=0), 0, atol=1e-8)

    def test_bad_files(self):
        for bad in ({"version": 2}, {"version": 1, "objects": [None]},
                    scene_data([Asset("Duplicate", "Box")]*2)):
            with self.assertRaises(ValueError):
                load_scene(json.dumps(bad))
        for extra in (dict(position_mm=(1, 2, np.nan)), dict(contact="false"),
                      dict(radius_mm=-1), dict(name="../a"), dict(mesh_base64="abc")):
            with self.assertRaises(ValueError):
                load_scene(json.dumps({"version": 1, "objects": [
                    {"kind": "Box", "name": "Box", **extra}]}))
        for ext in ("stl", "obj", "zip"):
            with self.assertRaises(ValueError):
                Asset.upload("Test", "bad." + ext, b"invalid")

    def test_contact_and_visibility_are_independent(self):
        wp.set_device("cpu")
        mesh = Asset.upload("Mesh", "test.stl", trimesh.creation.box().export(file_type="stl"))
        far = tuple(Asset(k, k) for k in KINDS) + (
            replace(mesh, contact=True, proxy="Convex hull"),)
        box = Asset("Near", "Box", visible=False, position_mm=(24, 0, -180))
        for model in ("digital-twin", "digital-twin-routed"):
            cfg = load_config(CONFIGS / (model + ".json"))
            for enabled in (False, True):
                items = (*far, replace(box, contact=enabled))
                robot = build_simulation(cfg, scene_objects=colliders(items))
                self.assertEqual("Near" in robot.scene_handles, enabled)
                points, normals = touching(robot, items)
                self.assertEqual(bool(len(points)), enabled)
                if enabled:
                    np.testing.assert_allclose(points[:, 0], .009, atol=.0001)
                    self.assertTrue((normals[:, 0] < -.99).all())
                robot.advance_frame(np.zeros(6))
                self.assertTrue(np.isfinite(robot.state_0.body_q.numpy()).all())


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.view = MagicMock()
        self.view.server.scene.add_mesh_simple.side_effect = lambda *args, **kwargs: MagicMock()
        self.install = MagicMock()
        self.ed = EnvironmentEditor(self.view, self.install)

    def action(self, name, arg=None, busy=False):
        self.ed.pending.put((name, arg))
        self.ed.process(busy)

    def test_drag_visual_only_and_restore(self):
        self.action("start")
        self.action("add", "Post")
        self.ed._drag(SimpleNamespace(target=SimpleNamespace(
            position=np.array([.032, 0, -.12]), wxyz=np.array([1., 0, 0, 0]))))
        self.ed.process(False)
        self.action("change", {"contact": False})
        self.action("duplicate")
        self.action("delete")
        self.action("apply")
        item, = self.ed.active
        self.assertEqual(item.position_mm, (32., 0., -120.))
        self.assertFalse(item.contact)
        self.assertTrue(item.visible)
        self.assertIsNone(self.ed.handles[item.name][2])
        self.install.assert_called_once_with((item,))
        self.view.paused.value = False
        self.ed.process(False)
        self.assertNotIn("Unpause", self.ed.status.content)
        self.action("start")
        self.action("delete")
        self.action("discard")
        self.assertEqual(self.ed.draft, (item,))
        client = MagicMock()
        self.action("save", client)
        self.assertEqual(load_scene(client.send_file_download.call_args.args[1]), (item,))

    def test_busy_resume_and_failed_apply_preserve_active_scene(self):
        self.action("start", busy=True)
        self.assertFalse(self.ed.editing)
        self.action("start")
        self.action("add", "Box")
        self.action("apply", busy=True)
        self.install.assert_not_called()
        self.assertEqual(self.ed.draft, ())
        self.action("start")
        self.action("add", "Sphere")
        self.install.side_effect = RuntimeError("failed")
        with self.assertLogs(level="WARNING"):
            self.action("apply")
        self.assertFalse(self.ed.active)
        self.assertTrue(self.ed.editing)
        self.view.paused.value = False
        self.ed.process(False)
        self.assertFalse(self.ed.draft)

    def test_cli_box_preserves_other_objects_and_pause(self):
        self.view.paused.value = False
        host, box = parse_request(["kole", "box", "--size", "30", "60", "60",
                                   "--at", "35", "0", "-180"])
        self.assertEqual(host, "kole")
        self.ed.command(parse_request(["kole", "sphere", "--no-contact"])[1], False)
        future = Future()
        self.action("cli", (box, future))
        sphere, item = future.result(timeout=1)["objects"]
        self.assertFalse(sphere["contact"])
        self.assertTrue(item["contact"])
        self.assertEqual(item["position_mm"], (35, 0, -180))
        self.assertFalse(self.view.paused.value)
        self.ed.command(parse_request(["kole", "box", "--no-contact"])[1], False)
        self.assertEqual(len(self.ed.active), 2)
        self.assertFalse(colliders(self.ed.active))
        self.ed.command({"action": "remove", "name": "box"}, False)
        self.assertEqual(len(self.ed.active), 1)
        with self.assertRaises(RuntimeError):
            self.ed.command(box, True)
        self.action("start")
        with self.assertRaises(RuntimeError):
            self.ed.command(box, False)
