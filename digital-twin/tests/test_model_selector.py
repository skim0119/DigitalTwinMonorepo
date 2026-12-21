import unittest
from unittest.mock import MagicMock

from viewer.model_selector import ModelSelector, PRESETS


class ModelSelectorTest(unittest.TestCase):
    def setUp(self):
        gui = MagicMock()
        self.start, self.target = list(PRESETS)[:2]
        self.panel = ModelSelector(gui, PRESETS[self.start])
        self.click = gui.add_button.return_value.on_click.call_args.args[0]
        self.panel.choice.value = self.target
        self.build = MagicMock()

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
        self.build.assert_called_once_with(PRESETS[self.target])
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
