from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import cv2 as cv
import numpy as np
import mac_record as recorder


class RecordingTest(unittest.TestCase):
    def test_record_and_process(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(recorder, "DATA", Path(tmp)),
        ):
            root = Path(tmp)
            for sub in ("regions", "intrinsics", "mac-profiles"):
                (root / sub).mkdir()
            cameras = []
            jpeg = cv.imencode(".jpg", np.full((720, 1280), 155, np.uint8))[1].tobytes()
            for side in ("left", "right"):
                name = "arm_webcam_" + side
                profile = dict(
                    serial=side,
                    name=name,
                    kind="registration",
                    arrival_lag_ms=78,
                    body_to_optical_mm=np.eye(4).tolist(),
                    camera_matrix=[[750, 0, 640], [0, 750, 360], [0, 0, 1]],
                    distortion=[0.0] * 5,
                    captured_ns=[123],
                )
                for sub in ("intrinsics", "mac-profiles"):
                    (root / sub / (name + ".json")).write_text(json.dumps(profile))
                (root / "regions" / (name + ".json")).write_text("[10,20,211,103]")
                cam = recorder.Camera(name)
                cam.process = Mock()
                cam.process.poll.return_value = None
                cam.last = time.monotonic_ns(), jpeg
                cameras.append(cam)
            rig = recorder.Rig(root, cameras)
            uid = str(uuid4())

            def send(_):
                for camera in cameras:
                    camera.clip.append(1_000_000_000, jpeg)
                    camera.clip.append(1_033_333_333, jpeg)

            with patch("mac_record.time.sleep", send):
                folder = Path(rig.command("start", uid)["folder"])
            with self.assertRaises(ValueError):
                rig.command("stop", str(uuid4()))
            report = rig.command("stop", uid)
            for camera in cameras:
                path = folder / camera.name
                self.assertEqual(report["cameras"][camera.name]["frames"], 2)
                self.assertFalse((path / "corrected").exists())
                self.assertEqual((path / "video.mjpeg").read_bytes(), jpeg * 2)
                recorder.export(path)
                frame = cv.imread(str(path / "corrected/000001.png"))
                self.assertEqual(frame.shape[:2], (103, 211))
                self.assertEqual((path / "video.mjpeg").read_bytes(), jpeg * 2)
            (root / "intrinsics" / (name + ".json")).write_text("{}")
            with self.assertRaises(ValueError):
                recorder.Camera(name)
