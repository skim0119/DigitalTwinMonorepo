import unittest
from unittest.mock import MagicMock, patch

from simulation import build_simulation
from spirob.config import load_config

from viewer.model_selector import ModelSelector, PRESETS, fit_label


class ModelSelectorTest(unittest.TestCase):
    def test_newton_vfp_cylinder_and_reset(self):
        import numpy as np
        from environment import Asset, colliders
        from solvers.vfp import COEFFICIENTS
        from spirob.paths import CONFIGS

        if not COEFFICIENTS.is_file():
            self.skipTest("Private VFP fit unavailable")
        path = CONFIGS / "newton-vfp.json"
        self.assertIn(path, self.panel.options.values())
        cfg = load_config(path)
        post = Asset("test", "Cylinder", position_mm=[45, 0, -150],
                     rotation_deg=[90, 0, 0], radius_mm=20, height_mm=180)
        free = build_simulation(cfg)
        arm = build_simulation(cfg, scene_objects=colliders([post]))
        initial = arm.ends.copy()
        for robot in (free, arm):
            for _ in range(30):
                robot.advance_frame(np.array([10, 0, 0, 0, 0, 0]))
        self.assertGreater(free.ends[-1, 0] - arm.ends[-1, 0], 0.005)
        self.assertTrue(np.any(arm.history.numpy()))
        arm.reset()
        np.testing.assert_allclose(arm.ends, initial)
        self.assertFalse(np.any(arm.history.numpy()))

    def test_gpu_solver_selection(self):
        with patch("solvers.newton.SpiRob") as robot, patch("simulation.wp") as warp:
            device = warp.get_device.return_value
            device.arch = 86
            for path in PRESETS.values():
                for objects in ((), (object(),)):
                    for cuda, kib, tiled in [(True, 99, True), (True, 64, False), (False, 99, False)]:
                        with self.subTest(path=path, contact=bool(objects), cuda=cuda, kib=kib):
                            device.is_cuda = cuda
                            device.max_shared_memory_per_block = kib * 1024
                            cfg = load_config(path)
                            cfg["solver"]["device"] = "cuda:0" if cuda else "cpu"
                            build_simulation(cfg, scene_objects=objects)
                            options = robot.call_args.kwargs
                            self.assertEqual(options["use_tile_gemm"], tiled)
                            expected = 64 if path.name != "digital-twin.json" else (10 if objects else 4)
                            self.assertEqual(options["substeps"], expected)

    def setUp(self):
        gui = MagicMock()
        self.panel = ModelSelector(gui, next(iter(PRESETS.values())))
        self.start, self.target = list(self.panel.options)[:2]
        self.click = gui.add_button.return_value.on_click.call_args.args[0]
        self.panel.choice.value = self.target
        self.build = MagicMock()

    def test_fit_labels(self):
        self.assertEqual(fit_label({}), "No fit")
        self.assertEqual(fit_label({"status": "newton_fit"}), "Undated fit")
        fit = {"status": "newton_fit", "fitted_on": "2026-12-08"}
        self.assertEqual(fit_label(fit), "2026-12-08")
        fit["status"] = "initialization_only_requires_refit"
        self.assertEqual(fit_label(fit), "Refit needed")

    def test_explicit_idle_switch(self):
        panel = self.panel
        panel.process("", self.build)
        self.build.assert_not_called()
        self.click(None)
        panel.process("Finish editing", self.build)
        self.assertTrue(panel.apply.disabled)
        panel.process("", self.build)
        self.build.assert_not_called()
        self.click(None)
        panel.process("", self.build)
        self.build.assert_called_once_with(list(PRESETS.values())[1])
        self.assertEqual(panel.active, self.target)
        self.assertTrue(panel.apply.disabled)

    def test_wait_for_cancellation_without_second_click(self):
        self.build.side_effect = [False, True]
        self.click(None)
        self.panel.process("", self.build)
        self.assertEqual(self.panel.active, self.start)
        self.assertTrue(self.panel.choice.disabled)
        self.assertTrue(self.panel.apply.disabled)
        self.panel.process("", self.build)
        self.assertEqual(self.panel.active, self.target)
        self.assertFalse(self.panel.choice.disabled)
        self.panel.process("", self.build)
        self.assertEqual(self.build.call_count, 2)

    def test_failed_build(self):
        self.build.side_effect = ValueError("Invalid material")
        self.click(None)
        with self.assertLogs(level="ERROR"):
            self.panel.process("", self.build)
        self.assertEqual(self.panel.active, self.start)
        self.assertIn("Invalid material", self.panel.status.content)

    def test_optional_vfp(self):
        with patch("solvers.vfp.COEFFICIENTS") as coefficients:
            coefficients.is_file.return_value = False
            panel = ModelSelector(MagicMock(), next(iter(PRESETS.values())))
            self.assertFalse(any(name.startswith("VFP") for name in panel.options))
            coefficients.is_file.return_value = True
            panel = ModelSelector(MagicMock(), next(iter(PRESETS.values())))
            panel.choice.value = "VFP · free space only — 2026-12-20"
            panel.pending.put(panel.choice.value)
            panel.process("", self.build)
            self.assertEqual(panel.active, panel.choice.value)
            self.assertIn("Contact is off", panel.status.content)

    def test_vfp_reset(self):
        import numpy as np
        from solvers.vfp import COEFFICIENTS

        if not COEFFICIENTS.is_file():
            self.skipTest("Private VFP fit unavailable")
        cfg = load_config(next(iter(PRESETS.values())).with_name("vfp.json"))
        arm = build_simulation(cfg)
        initial = arm.ends.copy()
        arm.advance_frame(np.arange(6.))
        moved = arm.ends.copy()
        self.assertFalse(np.array_equal(initial, moved))
        arm.reset()
        np.testing.assert_array_equal(arm.ends, initial)
        arm.advance_frame(np.arange(6.))
        np.testing.assert_array_equal(arm.ends, moved)
        with self.assertRaises(ValueError):
            arm.advance_frame(np.full(6, np.nan))
