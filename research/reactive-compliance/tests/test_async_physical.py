"""Offline receiver invariants with in-memory queues only."""

import queue
from types import SimpleNamespace
import unittest
import numpy as np
from async_physical import PhysicalAsync


class ReceiverTest(unittest.TestCase):
    def setUp(self):
        self.link = SimpleNamespace(requests=queue.Queue(8), responses=queue.Queue())
        self.net = PhysicalAsync(
            self.link, SimpleNamespace(hz=60, i=-1), rigid_tip=True
        )
        self.cmd = np.full(6, 0.4)

    def step(self, t, load=0.4):
        return self.net.step(t, np.full(6, load), self.cmd, None, None)

    def test_fresh_and_decay(self):
        self.step(0)
        self.step(0.05, 0.6)
        self.link.responses.put([0, 1, [0] * 6])
        self.link.responses.put([1, 2, [1] * 6])
        r = self.step(0.1)
        self.assertTrue(r["event"])
        self.assertEqual(len(r["replies"]), 2)
        before = self.net.release.copy()
        self.assertTrue(np.all(before > 0))
        self.assertTrue(self.step(0.16)["decaying"])
        np.testing.assert_allclose(self.net.release, before * np.exp(-0.06 / 0.38))

    def test_old_spikes_cannot_trigger(self):
        self.step(0)
        self.step(0.05, 0.6)
        self.link.responses.put([0, 1, [1] * 6])
        self.link.responses.put([1, 2, [1] * 6])
        r = self.step(0.16)
        self.assertFalse(r["event"])
        self.assertFalse(self.net.release.any())
        self.assertFalse(any(q["accepted"] for q in r["replies"]))

    def test_stream_loss(self):
        for i in range(9):
            self.step(i * 0.05)
        self.assertIsNotNone(self.net.fault)
        self.assertFalse(self.net.release.any())

    def test_reject_wrong_board_tick(self):
        self.step(0)
        self.link.responses.put([0, 3, [1] * 6])
        self.assertEqual(self.step(0.05)["status"], "disabled")

    def test_reject_wrong_period(self):
        with self.assertRaises(ValueError):
            PhysicalAsync(self.link, SimpleNamespace(hz=120, i=-1), rigid_tip=True)
