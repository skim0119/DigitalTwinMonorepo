import unittest
import cv2 as cv
import numpy as np
import wand_fit as wf

LENS = dict(
    camera_matrix=[[755.0, 0, 640], [0, 755.0, 360], [0, 0, 1]], distortion=[0.0] * 5
)
M = np.eye(4)
M[:3, 3] = [14, 13, 31]


def wand(t):
    a = 1.4 * np.sin(3 * t)
    axis = np.array([np.cos(a), np.sin(a), 0.3 * np.cos(4 * t)])
    return np.array(
        [110 * np.sin(4 * t), 80 * np.cos(2 * t), 970 + 170 * np.sin(t)]
    ) + np.outer([-175, 0, 325], axis / np.linalg.norm(axis))


def data():
    rows = []
    for i in range(50):
        t = 0.15 * i
        track = np.array([wand(t - j * 0.01) for j in range(1 if i < 5 else 25)])
        xy = wf.project(LENS, M, wand(t if i < 5 else t - 0.087))[0]
        rows.append(dict(stamp=i, track=track.tolist(), pixels=xy.tolist(), use=True))
    return rows


class TestWand(unittest.TestCase):
    def test_order(self):
        xyz = wand(0.2)
        np.testing.assert_allclose(wf.triplet(xyz[[2, 0, 1]]), xyz)
        with self.assertRaises(ValueError):
            wf.triplet(np.vstack((xyz, xyz + 1000)))

    def test_lag(self):
        rows = data()
        rows[12]["pixels"][1][0] += 50
        result = wf.fit(LENS, rows)
        self.assertEqual(result["arrival_lag_ms"], 87)
        self.assertEqual(result["excluded_stamps"], [12])
        self.assertLess(result["validation_px"], 0.1)
        rows[-1]["pixels"][0][0] += 100
        with self.assertRaisesRegex(ValueError, "Held-out"):
            wf.fit(LENS, rows)

    def test_detection(self):
        gray = np.full((720, 1280), 200, np.uint8)
        track = np.array([wand(0.6 - j * 0.01) for j in range(25)])
        uv, z = wf.project(LENS, M, track[9])
        self.assertIsNone(wf.detect(gray, LENS, M, track))
        for pt, d in zip(uv, z):
            cv.circle(
                gray,
                tuple(np.rint(pt).astype(int)),
                round(8 * 755 / d),
                70,
                -1,
                cv.LINE_AA,
            )
        np.testing.assert_allclose(wf.detect(gray, LENS, M, track), uv, atol=1.5)

    def test_uniform_translation(self):
        rows = data()
        for s in rows[5:]:
            p = np.array(s["track"][0])
            s["track"] = [(p + [j, 0, 0]).tolist() for j in range(25)]
            s["pixels"] = wf.project(LENS, M, p + [9, 0, 0])[0].tolist()
        with self.assertRaisesRegex(ValueError, "ambiguous|boundary"):
            wf.fit(LENS, rows)

    def test_panel(self):
        import mac_wand
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        w = mac_wand.Wand.__new__(mac_wand.Wand)
        rows = data()
        w.lens = LENS
        w.samples = rows[:5]
        w.initial = w.solution = None
        with tempfile.TemporaryDirectory() as folder, patch("mac_wand.time.sleep"):
            w.folder = Path(folder)
            for row in rows[5:]:
                image = np.full((720, 1280), 210, np.uint8)
                _, z = wf.project(LENS, M, np.array(row["track"][9]))
                for p, d in zip(row["pixels"], z):
                    cv.circle(
                        image,
                        tuple(np.rint(p).astype(int)),
                        round(8 * 755 / d),
                        70,
                        -1,
                        cv.LINE_AA,
                    )
                w.frame = lambda: (
                    row["stamp"],
                    cv.imencode(".jpg", image)[1].tobytes(),
                )
                w.tracking = None
                with patch("wand_fit.history", return_value=np.array(row["track"])):
                    w.action(dict(action="sweep"))
            self.assertGreater(sum(s["use"] for s in w.samples), 40)
            w.action(dict(action="fit"))
            self.assertLess(abs(w.solution["arrival_lag_ms"] - 87), 4)
            view = w.action(dict(action="review", index=5))
            w.action(dict(action="exclude", index=5, stamp=view["stamp"]))
            self.assertIsNone(w.solution)
            w.action(
                dict(
                    action="edit",
                    index=5,
                    stamp=view["stamp"],
                    pixels=rows[5]["pixels"],
                )
            )
            self.assertTrue(w.samples[5]["use"])

    def test_history(self):
        from types import SimpleNamespace

        stamp = 10**15
        times = range(-5, 270, 10)
        stream = SimpleNamespace(
            poses=[(stamp - i * 1000000, [0, 0, 0, 0, 0, 0, 1]) for i in times],
            clouds=[(stamp - i * 1000000, wand(0) + [i, 0, 0]) for i in times],
        )
        tr = wf.history(stream, stamp, True)
        np.testing.assert_allclose(tr[8], wand(0) + [80, 0, 0])
        del stream.clouds[5:10]
        with self.assertRaisesRegex(ValueError, "gap"):
            wf.history(stream, stamp, True)
