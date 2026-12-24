import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest

import cv2 as cv

import mac_lens
from test_lens_calibration import board


class CaptureTest(unittest.TestCase):
    def test_capture(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("mac_lens.DATA", Path(folder)),
            patch.object(mac_lens.Lens, "start"),
        ):
            s = mac_lens.Lens("arm_webcam_right", "test")

            def send(index, stamp):
                data = cv.imencode(".jpg", board(index))[1].tobytes()
                s.sample(stamp, data)

            send(0, 0)
            self.assertFalse(s.views)
            s.running = True
            for i in range(20):
                if s.result is not None:
                    break
                for k in range(3):
                    if s.result is None:
                        send(i, 3 * i + k + 1)
            self.assertIsNotNone(s.result, s.error)
            self.assertFalse(s.running)
            self.assertTrue(
                (Path(folder) / "intrinsics/arm_webcam_right.json").exists()
            )
            from unittest.mock import Mock

            active = Path(folder) / "intrinsics/arm_webcam_right.json"
            before = active.read_bytes()
            s = mac_lens.Lens("arm_webcam_right", "test")
            s.process = Mock()
            s.process.poll.return_value = None
            self.assertEqual(s.saved_count, 18)
            s.action(dict(action="add"))
            s.action(dict(action="undo"))
            self.assertEqual(len(s.views), 18)
            for i in (18, 19):
                send(i, 100 + i)
                send(i, 200 + i)
            self.assertEqual(len(s.views), 20)
            self.assertTrue(s.running)
            with patch("mac_lens.fit", side_effect=ValueError("test rejection")):
                s.action(dict(action="fit"))
            self.assertEqual(active.read_bytes(), before)
            self.assertTrue(s.extending)
            s.action(dict(action="fit"))
            self.assertFalse(s.extending)
            self.assertEqual(s.saved_count, 20)
            self.assertEqual(
                next(s.folder.glob("previous-*.json")).read_bytes(), before
            )
