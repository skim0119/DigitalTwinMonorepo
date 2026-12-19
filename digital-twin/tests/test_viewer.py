import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from visualization.interactive import InteractiveView


class ViewerTest(unittest.TestCase):
    def view(self, **options):
        robot = SimpleNamespace(length=0.3, n=2, tendon_angles=np.arange(6),
                                radii=[0.01, 0.01], link_half_lengths=[0.05, 0.05],
                                advance_frame=MagicMock())
        server = MagicMock()

        def widget(*_args, **kwargs):
            result = MagicMock()
            result.value = kwargs.get("initial_value", False)
            return result

        server.gui.add_slider.side_effect = widget
        server.gui.add_checkbox.side_effect = widget
        with patch.object(InteractiveView, "reset_view"), \
                patch.object(InteractiveView, "record_response"), \
                patch.object(InteractiveView, "render"), \
                patch("visualization.interactive.ActuationCSV") as csv, \
                patch("visualization.interactive.LinkPoseDownload"), \
                patch("visualization.interactive.CSVVideoDownload"):
            csv.return_value.data = None
            view = InteractiveView(robot, server, **options)
            return view, robot, server

    def test_twin_viewer_has_no_tendon_controls_and_advances_passively(self):
        view, robot, server = self.view(csv_controls=False, tendon_controls=False)
        self.assertEqual(view.sliders, [])
        self.assertIsNone(view.zero_button)
        self.assertEqual([call.args[0] for call in server.gui.add_slider.call_args_list], ["Zoom"])
        self.assertIn("Reset simulation", [call.args[0] for call in server.gui.add_button.call_args_list])
        with patch.object(view, "render"):
            view.frame()
        robot.advance_frame.assert_called_once_with()

    def test_standalone_viewer_keeps_tendon_controls(self):
        view, _, server = self.view()
        self.assertEqual(len(view.sliders), 6)
        self.assertIn("Release all tendons", [call.args[0] for call in server.gui.add_button.call_args_list])


if __name__ == "__main__":
    unittest.main()
