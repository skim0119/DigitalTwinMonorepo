"""Exercise the Pi workflow without a camera, display or network."""

import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile

import cv2 as cv
import numpy as np

from calibrate_pi import middle, Station
from profiles import resolve, optics, recording_regions
from camera_rig import Recorder
import json


class TestPi(unittest.TestCase):
    def test_rectangle_metadata(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("profiles.STORE", Path(folder) / "profiles"),
        ):
            s = Station()
            s.folder = Path(folder)
            s.cam = dict(name="arm_webcam_left", device="/dev/video0", fps=15)
            roi = [130, 50, 1150, 670]
            s.action(dict(action="roi", roi_px=roi))
            for bad in (
                [0, 0, 0, 10],
                [1, 1, 1280, 720],
                [-1, 1, 3, 4],
                [True, 0, 3, 5],
                [0.2, 0, 2, 3],
            ):
                with self.assertRaises(ValueError):
                    s.action(dict(action="roi", roi_px=bad))
            cams = [
                dict(s.cam),
                dict(s.cam, name="arm_webcam_right", device="/dev/video2"),
            ]
            recording_regions(cams)
            self.assertEqual(cams[0]["roi_px"], roi)
            self.assertIsNone(cams[1]["roi_px"])
            Recorder(cams, s.folder, calibrated=False)
            override = dict(s.cam, roi_px=None)
            recording_regions([override])
            self.assertIsNone(override["roi_px"])
            s.action(dict(action="roi", roi_px=None))
            fresh = dict(s.cam)
            recording_regions([fresh])
            self.assertIsNone(fresh["roi_px"])
            recorded = json.loads(
                (s.folder / s.cam["name"] / "camera.json").read_text()
            )
            self.assertEqual(recorded["roi_px"], roi)
            self.assertEqual(recorded["image_size"], [1280, 720])

    def test_wand(self):
        a = np.array([[100, 30, 5], [600, 30, 5], [250, 30, 5], [70, 80, 30]])
        np.testing.assert_equal(middle(a), a[2])
        with self.assertRaises(ValueError):
            middle(a[:2])
        with self.assertRaises(ValueError):
            middle(np.vstack([a, [480, 31, 5]]))

    @patch("profiles.subprocess.check_output", side_effect=FileNotFoundError)
    def test_uncontrolled(self, _):
        self.assertEqual(optics("/dev/video0", True), {})

    def test_lens_import(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("profiles.STORE", Path(folder) / "profiles"),
        ):
            s = Station()
            s.folder = Path(folder)
            s.cam = dict(name="arm_webcam_left", device="/dev/video0", fps=15)
            s.views = []
            s.lens = None
            lens = dict(
                name=s.cam["name"],
                kind="intrinsics",
                image_size=[1280, 720],
                camera_matrix=[[915, 0, 640], [0, 914, 360], [0, 0, 1]],
                distortion=[0] * 5,
                rms_px=0.23,
            )
            for bad in (
                dict(lens, name="arm_webcam_right"),
                dict(lens, image_size=[640, 480]),
                dict(lens, rms_px=2),
            ):
                with self.assertRaises(ValueError):
                    s.action(dict(action="import", lens=bad))
            s.action(dict(action="import", lens=lens))
            self.assertNotIn("body_to_optical_mm", s.lens)
            with self.assertRaises(ValueError):
                resolve([s.cam])
            s.lens = None
            s.action(dict(action="reuse"))
            self.assertEqual(s.lens["camera_matrix"], lens["camera_matrix"])

    def test_wand_and_persistence(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("profiles.STORE", Path(folder) / "profiles"),
        ):
            s = Station()
            s.folder = Path(folder)
            s.cam = dict(name="arm_webcam_one", device="/dev/video0", fps=15)
            s.settings = {}
            s.lock = False
            K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1.0]])
            s.lens = dict(
                camera_matrix=K.tolist(),
                distortion=[0.0] * 5,
                rms_px=0.2,
                image_size=[1280, 720],
            )
            pts = np.array(
                [
                    [x, y, z]
                    for x in (-120.0, 120.0)
                    for y in (-90.0, 90.0)
                    for z in (620.0, 780.0)
                ]
                + [[10.0, 5.0, 720.0]]
            )
            pix = cv.projectPoints(pts, np.zeros(3), np.zeros(3), K, None)[0].reshape(
                -1, 2
            )
            s.samples = []
            for i, (pt, uv) in enumerate(zip(pts, pix)):
                s.pending = dict(stamp=i, point=pt.tolist())
                s.action(dict(action="point", stamp=str(i), pixel=uv.tolist()))
            s.samples[-1]["pixel"][0] += 20
            with self.assertRaisesRegex(ValueError, "Last point"):
                s.action(dict(action="fit"))
            s.samples[-1]["pixel"][0] -= 20
            s.action(dict(action="fit"))
            s.action(dict(action="save"))
            c = dict(s.cam)
            resolve([c])
            self.assertLess(c["calibration"]["validation_px"], 1e-4)
            with self.assertRaises(ValueError):
                resolve([dict(s.cam, device="/dev/video1")])
