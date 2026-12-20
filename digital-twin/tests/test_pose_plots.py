import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from twin.pose_plots import PosePlots


class PosePlotTest(unittest.TestCase):
    def test_shared_marker_order_units_loss_and_reset(self):
        gui = MagicMock()
        gui.add_uplot.side_effect = [MagicMock() for _ in range(7)]
        names = ["base", "L1", "L2", "L3", "tip"]
        plots = PosePlots(gui, {"markers": dict.fromkeys(names), "frame": "world"})
        gui.add_dropdown.assert_not_called()
        self.assertEqual(len(plots.charts), 7)
        for call in gui.add_uplot.call_args_list:
            series = call.kwargs["series"][1:]
            self.assertEqual([item["label"] for item in series], names)
            self.assertEqual(len({item["stroke"] for item in series}), 5)
        poses = {name: [0, 0, 0, 0, 0, 0, 1] for name in reversed(names)}
        poses["tip"] = [.1, .2, -.3, .5, -.5, .5, -.5]
        plots.update(1, poses)
        plots.update(1, poses)
        np.testing.assert_allclose([chart.data[5][0] for chart in plots.charts],
                                   [100, 200, -300, .5, -.5, .5, -.5])
        plots.update(2, {"tip": poses["tip"]})
        plots.update(3, poses)
        x = plots.charts[0]
        np.testing.assert_allclose(x.data[1], [0, np.nan, 0])
        np.testing.assert_allclose(x.data[5], [100, 100, 100])
        plots.update(7, poses)
        self.assertEqual(x.data[0].tolist(), [2, 3, 7])
        plots.update(0, poses)
        self.assertEqual(x.data[0].tolist(), [0])
