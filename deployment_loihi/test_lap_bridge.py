"""Offline virtual time. No SSH or motor access."""

import unittest
from lap_bridge import stream


class RelayTest(unittest.TestCase):
    def exercise(self, teacher, gap=None, congested=False):
        now = 0.0
        arrivals = [i * 0.05 for i in range(200)]
        if gap is not None:
            arrivals = [max(t, gap + 0.4) if t >= gap else t for t in arrivals]
        inputs = []
        outputs = []
        ages = []
        ticks = []

        def poll(dt):
            nonlocal now
            if arrivals and arrivals[0] <= now + dt:
                now = max(now, arrivals.pop(0))
                i = len(inputs)
                inputs.append(i)
                return [i, [i % 32] * 6]
            now += dt
            return False

        def post(row):
            self.assertEqual(row[:2], [len(outputs), len(outputs) + 1])
            outputs.append(row)
            ages.append(now - row[0] * 0.05)

        def chip(q, i=None):
            nonlocal now
            if i is not None:
                self.assertEqual(i, len(ticks))
                self.assertEqual(q, [i % 32] * 6)
                ticks.append(i)
            else:
                self.assertFalse(ticks)
            # Mean service 47 ms for a 50 ms source. Sleeping after
            # the quick ticks used to let the outstanding queue grow.
            now += (0.009 if i % 2 else 0.085) if congested and i is not None else 0.009
            return [0] * 6

        count = stream(poll, post, chip, teacher, lambda: now)
        self.assertEqual(count, (200, 200))
        self.assertLess(max(ages), 1.5 if teacher else 0.1)

    def test_alternating_slow_and_fast_steps(self):
        self.exercise(True, congested=True)

    def test_direct(self):
        self.exercise(False)

    def test_midstream(self):
        self.exercise(True, 5.0)

    def test_final_frame(self):
        self.exercise(True, 199 * 0.05)

    def test_stale_idle(self):
        now = 0.0
        starts = []

        def poll(dt):
            nonlocal now
            now += dt
            return False if len(starts) < 2 else None

        def chip(q):
            nonlocal now
            starts.append(now)
            if len(starts) == 1:
                now += 0.304
                return None
            return [0] * 6

        self.assertEqual(stream(poll, None, chip, True, lambda: now), (0, 0))
        self.assertAlmostEqual(starts[1] - starts[0], 0.304)

    def test_missing_stream(self):
        now = 0.0

        def poll(dt):
            nonlocal now
            now += dt
            return False

        with self.assertRaisesRegex(RuntimeError, "No Pi samples"):
            stream(poll, None, lambda q: q, True, lambda: now)
