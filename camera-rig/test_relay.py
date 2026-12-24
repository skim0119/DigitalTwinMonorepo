import base64
import io
import json
from unittest.mock import patch, Mock
import unittest
import numpy as np
from mac_wand import Relay, web


class RelayTest(unittest.TestCase):
    def test_sync_and_wand(self):
        cloud = np.array([[0, 0, 0], [0.15, 0, 0], [0.5, 0, 0]], "<f4")
        raw = base64.b64encode(cloud).decode()
        frames = [
            ["clock", 1_000_000_000, 10_000_000_000],
            ["frame", 10_000_000_000, 10_000_000_000, [0, 0, 0, 0, 0, 0, 1], raw],
        ]
        proc = Mock(
            stdin=io.StringIO(),
            stdout=io.StringIO("".join(json.dumps(x) + "\n" for x in frames)),
        )
        with (
            patch("threading.Thread.start"),
            patch("select.select", return_value=([1], [], [])),
            patch("time.monotonic_ns", return_value=1_002_000_000),
        ):
            r = Relay("arm_webcam_right", io.StringIO())
            r.receive(proc)
            self.assertEqual(r.poses[0][0], 1_001_000_000)
            np.testing.assert_allclose(r.point(1_001_000_000), [150, 0, 0])
            with self.assertRaises(ValueError):
                r.point(1_101_000_000)
            np.testing.assert_allclose(web.middle(r.clouds[0][1]), [150, 0, 0])
