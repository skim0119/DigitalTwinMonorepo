"""Synthetic clocks, lens registration and real FFmpeg without USB access."""

import csv
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

from camera_rig import Camera, Recorder, check, timestamp
from register import reference_points, solve


def config(i):
    return dict(name=f"arm_webcam_{i}", device=f"/dev/video{i}", fps=15)


class CameraTest(unittest.TestCase):
    def test_time_bases(self):
        mono = 10**13
        wall = 10**18
        for kind, t in (("monotonic", mono), ("realtime", wall)):
            clock, when = timestamp(t // 1000 - 5000, 1, 10**6, mono, wall)
            self.assertEqual(clock, kind)
            self.assertEqual(when, mono - 5000000)
        with self.assertRaises(ValueError):
            timestamp(0, 1, 30, mono, wall)

    def test_timing_preflight(self):
        r = Recorder([], Path("."))
        r.streams = [SimpleNamespace(cam=config(1), recent=[1, 2, 3])]
        frames = [dict(monotonic_ns=2, bodies={"arm_webcam_1": None})]
        self.assertEqual(r.verify_timing(frames)["arm_webcam_1"][1], 0)
        frames[0]["monotonic_ns"] = 31_000_000
        with self.assertRaises(RuntimeError):
            r.verify_timing(frames)

    def test_devices(self):
        check([config(1), config(2)], False)
        with self.assertRaises(ValueError):
            check([config(1), config(1)], False)
        with self.assertRaises(ValueError):
            check([dict(config(1), device="/dev/video2;foo")], False)

    def test_registration(self):
        cam = config(1)
        bodies = {
            cam["name"]: [0.1, 0.2, 0.3, 0, 0, 0, 1],
            "anchor": [0.12, 0.23, 0.4, 0, 0, 0, 1],
        }
        anchors = [
            dict(body="anchor", offset_mm=[x, y, z])
            for x in (-90, 90)
            for y in (-60, 60)
            for z in (0, 50)
        ]
        obj = reference_points(bodies, cam["name"], anchors)
        np.testing.assert_allclose(obj[0], [-70, -30, 100])
        K = np.array([[700.0, 0, 640], [0, 702, 360], [0, 0, 1]])
        lens = dict(
            name=cam["name"],
            device=cam["device"],
            camera_matrix=K.tolist(),
            distortion=[0.0] * 5,
            image_size=[1280, 720],
            rms_px=0.2,
        )
        r = np.array([0.1, -0.1, 0.3])
        t = np.array([12.0, 26.0, 320.0])
        pix = cv.projectPoints(obj, r, t, K, None)[0].reshape(-1, 2)
        result = solve(lens, obj, pix)
        self.assertLess(result["registration_rms_px"], 1e-5)
        np.testing.assert_allclose(
            np.array(result["body_to_optical_mm"])[:3, 3], t, atol=1e-5
        )
        check([dict(cam, calibration=dict(lens, **result))])
        pix[3] += 100
        with self.assertRaises(ValueError):
            solve(lens, obj, pix)

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires FFmpeg")
    def test_two_streams(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=1280x720:r=15",
                    "-t",
                    "4",
                    "-c:v",
                    "mjpeg",
                    str(folder / "input.mkv"),
                ],
                check=True,
            )
            cameras = [Camera(config(i), folder) for i in range(2)]
            for c in cameras:
                c.launch(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-loglevel",
                        "warning",
                        "-copyts",
                        "-re",
                        "-readrate_initial_burst",
                        "0.01",
                        "-itsoffset",
                        str(time.monotonic() - 0.2),
                        "-i",
                        str(folder / "input.mkv"),
                    ]
                )
            try:
                time.sleep(0.85)
                self.assertTrue(all(c.ready() for c in cameras))
            finally:
                reports = [c.stop() for c in cameras]
            for camera, report in zip(cameras, reports):
                self.assertIsNone(report["issue"])
                self.assertGreater(report["frames"], 5)
                with (camera.folder / "frames.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), report["frames"])
                with (camera.folder / "video.mjpg").open("rb") as f:
                    for row in rows:
                        self.assertEqual(f.tell(), int(row["offset"]))
                        frame = np.frombuffer(f.read(int(row["bytes"])), np.uint8)
                        self.assertEqual(
                            cv.imdecode(frame, cv.IMREAD_COLOR).shape, (720, 1280, 3)
                        )
                    self.assertFalse(f.read())
