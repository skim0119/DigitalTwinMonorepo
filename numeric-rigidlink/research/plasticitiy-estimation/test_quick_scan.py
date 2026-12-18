import unittest
import numpy as np
import quick_scan as q


class QuickTests(unittest.TestCase):
    def test_directions(self):
        angle = np.linspace(-np.pi, np.pi, 101)
        side = np.sign(angle + 0.0001)
        u, v = q.commands(side, angle, np.zeros_like(side))
        for cmd in (u, v):
            self.assertGreaterEqual(cmd.min(), -1e-12)
            self.assertLessEqual(cmd.sum(1).max(), 26.00001)

        def res(x):
            return (x * q.s.C["tendon_gains"]) @ q.m.D

        np.testing.assert_allclose(
            res(v),
            -12.6 * res(u) / np.linalg.norm(res(u), axis=1, keepdims=True),
            atol=1e-10,
        )

    def test_score(self):
        t = (np.arange(800) + 1) / 20
        r = np.array([q.ref(a, 1.0, 20) for a in t])
        data = dict(
            pos=r[None].copy(),
            axis=np.broadcast_to([0.0, 0.0, -1.0], (1, 800, 3)).copy(),
        )
        side = np.ones(1)
        self.assertTrue(q.metrics(data, side)["ok"][0])
        data["axis"][0, 0, 2] = -0.96
        self.assertFalse(q.metrics(data, side)["ok"][0])
        data["axis"][0, 0, 2] = -1
        data["pos"][0, -1, 1] += 2.1
        self.assertEqual(q.metrics(data, side)["fraction"][0], 799 / 800)

    def test_ensemble(self):
        rng = np.random.default_rng(319)
        x = rng.normal(size=(36, 2, 3, 6)) * q.SIGMA
        y = rng.normal(size=(36, 19, 3))
        weights = q.fit(x, y)
        np.testing.assert_allclose(q.infer(x, weights).mean(0), y.mean(0), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
