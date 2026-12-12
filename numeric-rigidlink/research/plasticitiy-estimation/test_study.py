"""Unit checks for the data reduction and conditional identifiability arguments."""

import unittest

import numpy as np

import evaluate as ev


class StudyChecks(unittest.TestCase):
    def test_log_likelihood(self):
        rng = np.random.default_rng(91)
        x = rng.normal(size=(5, 40))
        y = rng.normal(size=(3, 40))
        direct = -0.5 * np.sum((y[:, None] - x) ** 2, axis=-1)
        w = ev.normalize(ev.scores(y, x))
        np.testing.assert_allclose(w, ev.normalize(direct))
        np.testing.assert_allclose(
            ev.normalize(ev.scores(y, np.tile(x[0], (5, 1)))), 0.2
        )

    def test_temporal_whitening(self):
        x = np.random.default_rng(92).normal(size=(1, 7, 3, 6))
        z = ev.features(x * ev.SIGMA, offset=True)
        flat = x[0].reshape(7, -1)
        expected = np.sum(flat * np.linalg.solve(np.eye(7) + np.ones((7, 7)), flat))
        np.testing.assert_allclose((z * z).sum(), expected)

    def test_bayes_risk(self):
        rng = np.random.default_rng(93)
        p = rng.normal(size=(8, 19, 3))
        lib = np.zeros((8, 30, 3, 6))
        pairwise = (p[:, None] - p) ** 2
        np.testing.assert_allclose(
            ev.design_score(lib, p) ** 2, 0.5 * pairwise.sum(-1).mean()
        )

    def test_separation(self):
        # Synthetic sliding moment, with preceding increments known exactly.
        d = np.exp(-1 / 240 / np.array([0.341, 0.149]))
        g = (d - 1) / np.log(d)
        q = np.sin(np.arange(8) * 0.2)
        b = np.array([0.172, 3.139])
        p, z0 = 0.017, np.array([0.011, -0.004])
        z = z0.copy()
        v = np.zeros(2)
        R = []
        for i in range(7):
            moment = q[i] - p + b @ (d * z)
            R.append(moment - q[i] - b @ (d * v))
            z = d * z + g * (q[i + 1] - q[i])
            v = d * v + g * (q[i + 1] - q[i])
        A = np.column_stack([-np.ones(3), b * d ** np.arange(5, 8)[:, None]])
        np.testing.assert_allclose(
            np.linalg.solve(A, R[4:]), np.r_[p, z0], atol=1.0e-10
        )

    def test_bootstrap_pairing(self):
        e = np.array([1.0, 4.0, 9.0, 16.0])
        np.testing.assert_allclose(ev.interval(e, e), [0, 0])


if __name__ == "__main__":
    unittest.main()
