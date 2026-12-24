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
