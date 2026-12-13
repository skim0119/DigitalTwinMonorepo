import unittest
from monitor import Session


class TestMonitor(unittest.TestCase):
    def test_stream(self):
        s = Session("example")
        s.add(dict(kind="geometry", radius_mm=50, start_deg=-90))
        s.add(dict(kind="protocol", period_s=57.14))
        row = dict(
            kind="sample",
            t=1.0,
            stamp=123,
            phase=0.0,
            world_xyz_mm=[0, -50, -250],
            command=[0.1] * 6,
            load=[0.12] * 6,
            acquired=False,
            laps=0,
        )
        s.add(row)
        self.assertIsNone(s.meta["acquired"])
        s.add(dict(row, t=1.1, acquired=True))
        self.assertEqual(s.rows[-1][17], 0.1)
        self.assertEqual(s.meta["acquired"], 1.1)
        self.assertEqual(s.meta["start"], -90)
        self.assertEqual(s.rows[-1][5:11], [0.1] * 6)
        self.assertEqual(s.rows[-1][11:17], [0.12] * 6)
        s.add(dict(kind="abort", reason="Lap deadline"))
        self.assertEqual(s.meta["end"], "Lap deadline")
        with self.assertRaises(ValueError):
            s.add(dict(row, phase=float("nan")))
