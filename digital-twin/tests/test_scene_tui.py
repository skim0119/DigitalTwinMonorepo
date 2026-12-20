import curses
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

from environment import Asset, scene_data
from scene_tui import parse_request
from scene_panel import PRESETS, Panel, cache_path, transformed
from visualization.environment_editor import EnvironmentEditor


def wire(value):
    return json.loads(json.dumps(value))


class ScenePanelTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "state.json"
        self.panel = Panel("kole", PRESETS, self.path)
        self.editor = EnvironmentEditor(MagicMock(), MagicMock())
        self.editor.view.paused.value = False

    def sync(self, panel, action="status"):
        request = {"action": action}
        if action == "patch":
            request["changes"] = panel.changes()
        panel.update_live(wire(self.editor.command(wire(request), False)))

    def test_default_and_per_host_cache(self):
        self.assertEqual(parse_request(["kole"])[1]["action"], "tui")
        self.assertEqual(parse_request(["kole", "list"])[1]["action"], "list")
        self.assertNotEqual(cache_path("kole", PRESETS), cache_path("local", PRESETS))
        self.assertNotEqual(cache_path("kole", PRESETS), cache_path("kole", self.path))
        self.assertFalse(self.path.exists())

    def test_transforms_flags_and_resume(self):
        p = self.panel
        self.sync(p)
        for key in " c+\t\t\te22.5\n\t\t\t+":
            p.key(ord(key))
        box = p.changes()["box"]["after"]
        self.assertEqual(box["position_mm"], [36, 0, -180])
        self.assertEqual(box["rotation_deg"], [22.5, 0, 0])
        self.assertEqual(box["size_mm"], [31.5, 63, 63])
        self.assertTrue(box["visible"])
        self.assertFalse(box["contact"])
        self.assertEqual(p.key(10), "apply")
        self.sync(p, "patch")
        self.assertFalse(p.changes())
        p.key(ord(" "))
        restored = Panel("kole", PRESETS, self.path)
        self.sync(restored)
        self.assertIsNone(restored.changes()["box"]["after"])
        self.sync(restored, "patch")
        self.assertEqual(self.editor.active, ())
        restored.key(ord(" "))
        self.assertEqual(restored.changes()["box"]["after"], box)
        self.assertFalse(self.editor.view.paused.value)

    def test_one_reset_for_batch_and_conflict(self):
        p = self.panel
        extra = Asset("fixture", "Box")
        self.editor.active = (extra,)
        self.sync(p)
        p.key(ord(" "))
        p.key(curses.KEY_DOWN)
        p.key(ord(" "))
        self.sync(p, "patch")
        self.editor.apply_scene.assert_called_once()
        self.assertEqual([a.name for a in self.editor.active], ["fixture", "box", "sphere"])
        p.key(ord("v"))
        self.editor.active = (extra, Asset("box", "Box"), Asset("sphere", "Sphere", radius_mm=70))
        with self.assertRaisesRegex(ValueError, "another viewer"):
            self.sync(p, "patch")
        self.editor.apply_scene.assert_called_once()
        self.assertEqual(self.editor.active[-1].radius_mm, 70)
        with self.assertRaisesRegex(RuntimeError, "active control"):
            self.editor.command({"action": "patch", "changes": p.changes()}, True)

    def test_scene_as_palette_and_scale_bounds(self):
        path = self.path.with_name("palette.json")
        path.write_text(json.dumps(scene_data([Asset("pole", "Capsule", radius_mm=7,
                                                     height_mm=90, contact=False)])))
        p = Panel("kole", path, self.path)
        p.field = 6
        p.adjust(1.5)
        scaled = transformed(p.items["pole"], p.states["pole"])
        self.assertEqual((scaled["radius_mm"], scaled["height_mm"]), (10.5, 135))
        with self.assertRaises(ValueError):
            p.adjust(0)
        p.key(ord("r"))
        self.assertEqual(p.states["pole"]["values"][-1], 1)
        self.assertFalse(p.states["pole"]["contact"])

    def test_first_connection_does_not_replace_existing_objects(self):
        p = self.panel
        self.editor.active = (Asset("box", "Box", size_mm=(80, 40, 30)),
                              Asset("post", "Sphere"))
        self.sync(p)
        self.assertFalse(p.changes())
        self.assertTrue(p.states["box"]["enabled"])
        self.assertIsNone(p.key(10))
        self.editor.apply_scene.assert_not_called()
