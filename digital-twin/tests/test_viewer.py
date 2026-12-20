import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from spirob.geometry import read_link_geometry
from visualization.interactive import InteractiveView
from visualization.links import LINK_COLOR, tapered_link_mesh


class ViewerTest(unittest.TestCase):
    def view(self, **options):
        robot = SimpleNamespace(length=0.3, n=2, tendon_angles=np.arange(6),
                                radii=[0.02, 0.01], link_half_lengths=[0.012, 0.0002],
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

    def test_printed_tip_clears_previous_link_and_wall_tapers(self):
        lengths, _, radii = read_link_geometry()
        joint = 0.0
        for length, radius in zip(lengths, radii):
            vertices = tapered_link_mesh(radius, length / 2).vertices
            z = vertices[:, 2].astype(float) + joint - length / 2
            self.assertLessEqual(z.max(), joint + 1e-8)
            if joint:
                self.assertLessEqual(z.max(), previous_end + 1e-8)
            previous_end = z.min()
            joint -= length
            outer = vertices[np.hypot(*vertices[:, :2].T) > 0.9 * radius]
            self.assertLess(np.hypot(*outer[outer[:, 2].argmin(), :2]),
                            np.hypot(*outer[outer[:, 2].argmax(), :2]))
        self.assertAlmostEqual(z.max() - z.min(), 1.16 * radii[-1], places=7)

    def test_force_view_uses_routed_link_geometry(self):
        _, robot, server = self.view()
        calls = server.scene.add_mesh_simple.call_args_list
        self.assertEqual(len(calls), robot.n)
        for i, call in enumerate(calls):
            expected = tapered_link_mesh(robot.radii[i], robot.link_half_lengths[i])
            self.assertEqual(call.args[0], f"/arm/link_{i}")
            np.testing.assert_array_equal(call.args[1], expected.vertices)
            np.testing.assert_array_equal(call.args[2], expected.indices.reshape(-1, 3))
            self.assertEqual(call.kwargs["color"], LINK_COLOR)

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
