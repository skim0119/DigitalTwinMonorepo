import unittest

import numpy as np

from experiment.retune import RUNS, program, check_load


class RetuneTest(unittest.TestCase):
    def test_bad_load_stops_collection(self):
        prior = np.full(6, .1)
        for value in (np.nan, -.2, .6, 3., 30.8):
            with self.assertRaises(RuntimeError):
                check_load(np.r_[value, prior[1:]], 3., prior, .01)
        check_load(prior, 3., prior, .02)

    def test_all_linear_segments(self):
        for name in RUNS:
            previous = np.full(6, .1)
            seen = set()
            for phase, duration, end in program(name):
                with self.subTest(run=name, phase=phase):
                    self.assertGreater(duration, 0)
                    self.assertTrue(np.all((.1 <= end) & (end <= 2.5)))
                    self.assertLessEqual(np.max(abs(end - previous)) / duration, .5)
                    self.assertLessEqual(np.count_nonzero((previous > .1) | (end > .1)), 2)
                    seen.update(np.where(end > .1)[0])
                    previous = end
            self.assertEqual(seen, set(range(6)))
            np.testing.assert_allclose(previous, .1)
