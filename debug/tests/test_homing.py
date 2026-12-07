import unittest
from unittest.mock import Mock, patch

from debug import homing


class HomingTest(unittest.TestCase):
    def test_releases_after_correction_and_checks_measured_load(self):
        rig = Mock()
        rig.ready.return_value = True
        clock = [0.0]
        rows = []

        def poll(_):
            clock[0] += 0.05
            load = 0.3 if clock[0] < 3 else 0.1
            rig.pid_status.return_value = [(load,)] * 6
            x = 8 if clock[0] < 1 else 0
            return clock[0], (x, 0, -250, 0, 0)

        with patch.object(homing.time, "monotonic", lambda: clock[0]):
            result, _, _ = homing.home(rig, poll, rows.append, 1, 100, 2)
        self.assertEqual(result, "homed")
        self.assertGreaterEqual(clock[0], 4.5)
        self.assertTrue(any(max(row[7:13]) > 0.1 for row in rows))
        self.assertEqual(rows[-1][7:13], (0.1,) * 6)
