import unittest
from temporal_gate import TemporalGate
from timed_reflex import TimedReflex
import numpy as np


class TemporalTests(unittest.TestCase):
    def test_blank_reset_and_lockout(self):
        g = TemporalGate(3354, 1664)
        for _ in range(40):
            self.assertFalse(g.step([1]*6))
        self.assertFalse(g.step([1]))
        self.assertTrue(g.step([1]))
        for _ in range(119):
            self.assertFalse(g.step([1]*6))
        self.assertTrue(g.step([1,1]))

    def test_guarded_output(self):
        net = TimedReflex(dual=True, amplitude=.018, temporal=dict(decay=3354, threshold=1664))
        cmd = np.full(6, .3)
        events = []
        for i in range(260):
            load = cmd if i<41 else cmd+.13
            r = net.step(i*.051, load, cmd, None, None)
            if r['event']:
                events.append(i)
            self.assertTrue(np.all((net.release>=0)&(net.release<=.018)))
            if i==50:
                self.assertTrue(np.any(net.release>0))
        self.assertEqual(events[0],41)
        self.assertGreaterEqual(min(np.diff(events)),120)
