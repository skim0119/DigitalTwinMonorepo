import unittest
from unittest.mock import MagicMock, patch

from simulation import build_simulation
from spirob.config import load_config

from viewer.model_selector import ModelSelector, PRESETS, fit_label


class ModelSelectorTest(unittest.TestCase):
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
