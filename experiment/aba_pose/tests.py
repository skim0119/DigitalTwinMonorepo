from bench import to_world
from controller import BASE, COUNT, phase, ref, Loop, world_to_model
from supervisor import Supervisor
from mechanics import start, markers
from concurrent.futures import Future
import numpy as np
import unittest


class Checks(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(COUNT * 0.25, 373)
        np.testing.assert_allclose(ref(18), ref(270), atol=1e-9)
        self.assertGreater(np.linalg.norm(ref(18)[:3] - ref(198)[:3]), 100)
        self.assertEqual(
            [phase(i)[0] for i in [40, 328, 424, 856, 1144, 1432]],
            ["A", "bend", "A", "B", "A", "release"],
        )

    def test_watchdogs(self):
        world = to_world(markers(start))
        np.testing.assert_allclose(world_to_model(world), markers(start), atol=1e-10)
        s = Supervisor()
        self.addCleanup(s.close)
        s.frame_in(world, 1.0, 1.0)
        self.assertFalse(s.due(1.095, 1.1, 0.86))
        self.assertTrue(s.due(1.01, 1.0, 0.76))
        with self.assertRaisesRegex(RuntimeError, "missed fresh observation"):
            s.due(1.2, 1.0, 0.76)
        for fault in [
            "load",
            "timing",
            "stale",
            "frozen",
            "nan",
            "stamp",
            "spacing",
            "proposal",
            "deadline",
            "refresh",
            "duplicate",
        ]:
            with self.subTest(fault=fault):
                s.fault = None
                s.pending = None
                s.last_send = None
                s.frame = None
                s.previous = None
                s.last_load = None
                s.frame_in(world, 1.0, 1.0)
                with self.assertRaises(RuntimeError):
                    if fault == "load":
                        s.refresh(1.01, BASE * 8)
                    if fault == "timing":
                        s.frame_in(world, 1.24, 1.24)
                    if fault == "stale":
                        s.refresh(1.24, BASE)
                    if fault == "frozen":
                        s.frame_in(world, 1.12, 1.12)
                        s.frame_in(world, 1.24, 1.24)
                    if fault == "nan":
                        s.frame_in(world * np.nan, 1.01, 1.01)
                    if fault == "stamp":
                        s.frame_in(world, 1.0, 1.01)
                    if fault == "spacing":
                        bad = world.copy()
                        bad[3, 2] += 0.03
                        s.frame_in(bad, 1.01, 1.01)
                    if fault == "proposal":
                        s.pending = Future()
                        s.pending.set_result((BASE * 10, None, None, None))
                        s.source = 1.0
                        s.refresh(1.05, BASE)
                    if fault == "deadline":
                        s.pending = Future()
                        s.source = 0.8
                        s.refresh(1.05, BASE)
                    if fault == "refresh":
                        s.last_send = 0.8
                        s.refresh(1.05, BASE)
                    if fault == "duplicate":
                        s.pending = Future()
                        s.request(1.01, BASE)
                with self.assertRaises(RuntimeError):
                    s.refresh(1.02, BASE)


if __name__ == "__main__":
    unittest.main()
