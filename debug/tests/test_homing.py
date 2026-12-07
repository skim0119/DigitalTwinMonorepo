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

    def test_orientation_affects_off_center_command_and_high_load_releases(self):
        def trial(tilt):
            rig = Mock()
            rig.ready.return_value = True
            clock = [0.0]
            rows = []

            def poll(_):
                clock[0] += 0.05
                load = 2.55 if 0.5 <= clock[0] < 1 else 0.1
                rig.pid_status.return_value = [(load,)] + [(0.1,)] * 5
                return clock[0], (8, 0, -250, 0, tilt)

            with patch.object(homing.time, "monotonic", lambda: clock[0]):
                homing.home(rig, poll, rows.append, 1, 1.5, 2)
            return rows

        rows = trial(12)
        self.assertNotEqual(rows[0][7:13], trial(0)[0][7:13])
        release = next(i for i, row in enumerate(rows) if row[1] == "tension_backoff")
        self.assertLess(max(rows[release][7:13]), max(rows[release-1][7:13]))
        self.assertEqual(rows[-1][1], "center")
