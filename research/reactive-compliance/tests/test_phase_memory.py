import unittest
import numpy as np
from phase_memory import PhaseMemory


class Plasticity(unittest.TestCase):
    def test_retention_tail(self):
        m = PhaseMemory(2)
        events = [[i * 20, i % 120] for i in range(252)]
        m.advance(events[:42])
        q = np.full(6, 0.4)
        m.observe(0, 0, 1.8, 1.0, q, [0] * 6)
        self.assertTrue(m.observe(50, 2.62, 2.16, 0.0, q, [1, 1, 0, 0, 0, 0]))
        self.assertFalse(m.current.any())
        w = m.w.copy()
        self.assertGreater(w.max(), 10)
        m.advance(events[42:240])
        np.testing.assert_allclose(m.w, 0.8 * w)
        m.advance(events[240:])
        self.assertFalse(m.observe(1500, 81, 12.7, 1.0, q, [1, 1, 0, 0, 0, 0]))
        np.testing.assert_allclose(PhaseMemory(3, m.encode()).w, 0.8 * w, rtol=1e-6)

    def test_invalid_resume(self):
        with self.assertRaises(ValueError):
            PhaseMemory(3, "abc=")
        with self.assertRaises(ValueError):
            PhaseMemory(4)

    def test_cap(self):
        m = PhaseMemory(3)
        for i in range(10):
            m.observe(i, i * 10, 1.0, 1.0, np.full(6, 0.92), [1] * 6)
        self.assertEqual(m.w.max(), 120)
