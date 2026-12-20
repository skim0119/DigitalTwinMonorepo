import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twin.pose_plots import PosePlots


class PosePlotTest(unittest.TestCase):
    def test_selection_units_loss_and_reset(self):
        gui = MagicMock()
        gui.add_uplot.side_effect = [MagicMock(), MagicMock()]
        plots = PosePlots(gui, {"markers": {"base": 0, "tip": -1}, "frame": "world"})
        plots.marker.value = "tip"
        poses = {"tip": [.1, .2, -.3, .5, -.5, .5, -.5], "base": [0, 0, 0, 0, 0, 0, 1]}
        plots.update(1, poses)
        np.testing.assert_allclose(np.ravel(plots.position.data), [1, 100, 200, -300])
        np.testing.assert_allclose(np.ravel(plots.orientation.data), [1, .5, -.5, .5, -.5])
        plots.marker.value = "base"
        plots.update(1, poses)
        self.assertEqual(plots.position.data[1].tolist(), [0])
        plots.update(2, {})
        self.assertFalse(plots.position.visible)
        plots.update(3, poses)
        self.assertEqual(plots.position.data[0].tolist(), [3])
        plots.update(0, poses)
        self.assertEqual(plots.position.data[0].tolist(), [0])
