import json
from pathlib import Path
import tempfile
import unittest

import cv2 as cv
import numpy as np

from lens_calibration import calibrate, detect, frames


def board(i):
    squares = ((np.indices((10, 7)).sum(axis=0) % 2) * 255).astype(np.uint8)
    texture = cv.resize(squares, (700, 1000), interpolation=cv.INTER_NEAREST)
    K = np.array([[950., 0, 640], [0, 950., 360], [0, 0, 1]])
    corners = np.float32([[-87.5, -125, 0], [87.5, -125, 0],
                          [87.5, 125, 0], [-87.5, 125, 0]])
    rotation = np.array([.22 * (i % 3 - 1), .19 * (i % 5 - 2), .1 * (i % 4 - 2)])
    translation = np.array([(i % 5 - 2) * 123., (i // 5 - 1.5) * 49., 565.])
    projected = cv.projectPoints(corners, rotation, translation, K, None)[0]
    homography = cv.getPerspectiveTransform(
        np.float32([[0, 0], [700, 0], [700, 1000], [0, 1000]]), projected)
    return cv.warpPerspective(texture, homography, (1280, 720), borderValue=255)


class CalibrationTest(unittest.TestCase):
    def test_distant_board(self):
        # 17 px per square puts the inner corners at 1.25% of a 720p image.
        for pitch, accepted in ((17, True), (13, False)):
            gray = np.full((720, 1280), 210, np.uint8)
            tiles = np.indices((10, 7)).sum(axis=0) % 2
            gray[200:200+10*pitch, 400:400+7*pitch] = cv.resize(
                (tiles * 255).astype(np.uint8), (7*pitch, 10*pitch),
                interpolation=cv.INTER_NEAREST)
            reason, view = detect(gray, (6, 9))
            self.assertEqual(view is not None, accepted, reason)
            if not accepted:
                self.assertEqual(reason, "Board too small")

    def test_padded_packets_and_truncated_frame(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "video.mjpg"
            jpeg = cv.imencode(".jpg", board(0))[1].tobytes()
            path.write_bytes(jpeg.ljust(256 * 1024 - 1, b"x") + jpeg + b"\xffpadding")
            self.assertEqual(list(frames(path)), [jpeg, jpeg])
            path.write_bytes(jpeg + jpeg[:-4])
            with self.assertRaisesRegex(ValueError, "Incomplete video"):
                list(frames(path))

    def test_selection_and_fit(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            blurred = cv.GaussianBlur(board(7), (31, 31), 6)
            self.assertIsNotNone(detect(blurred, (6, 9))[0])
            with (folder / "video.mjpg").open("wb") as out:
                for image in [blurred, board(0), *map(board, range(20))]:
                    out.write(cv.imencode(".jpg", image)[1].tobytes())
            result = calibrate(folder, (6, 9), lambda n: None)
            self.assertAlmostEqual(result["camera_matrix"][0][0], 950, delta=25)
            self.assertNotIn(0, result["frame_indices"])
            self.assertLessEqual(len(result["frame_indices"]), 20)
            self.assertTrue(json.loads((folder / "calibration.json").read_text()))

    def test_repeated_pose(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "video.mjpg").write_bytes(cv.imencode(".jpg", board(8))[1].tobytes() * 14)
            with self.assertRaisesRegex(ValueError, "distinct views"):
                calibrate(folder, (6, 9), lambda n: None)
            self.assertFalse((folder / "calibration.json").exists())


if __name__ == "__main__":
    unittest.main()
