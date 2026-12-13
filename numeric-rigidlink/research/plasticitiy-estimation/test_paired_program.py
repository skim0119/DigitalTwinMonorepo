"""Small paired-program integration and pairing checks."""

import unittest
import numpy as np
import jax
import paired_program as pp


class TestTwin(unittest.TestCase):
    def test_matched(self):
        m = len(pp.ACTIONS)
        p = np.zeros((4, m, 19, 3))
        p[0, 4] = pp.GOAL[0]
        p[1, 7] = pp.GOAL[1]
        ids, cost = pp.choose(p, np.tile(np.eye(3), (2, 1, 19)))
        np.testing.assert_array_equal(ids, [4, 7, 4, 7])
        np.testing.assert_array_equal(cost.min(1), 0)

    def test_release(self):
        t = np.array([0.0, 0.5, 1.0, 89.0, 89.5, 90.0, 91.0])
        np.testing.assert_allclose(pp.envelope(t, 90), [0, 0.5, 1, 1, 0.5, 0, 0])
        np.testing.assert_allclose(pp.envelope(t, 0), 0)

    def test_frozen(self):
        @jax.jit
        def trial(u, on):
            return pp.trajectory(pp.s.blank(), u, on, 240, 20, 1)

        a = pp.ACTIONS[13]
        x, tr = trial(a, False)
        np.testing.assert_array_equal(x[1], pp.s.blank()[1])
        self.assertGreater(np.linalg.norm(tr["tip"][-1, :2]), 1)
        self.assertGreater(np.linalg.norm(x[3]), 0)
        self.assertEqual(len(tr["tip"]), 105)
        with_flow, _ = trial(a, True)
        self.assertGreater(np.linalg.norm(with_flow[1] - x[1]), 0)


if __name__ == "__main__":
    unittest.main()
