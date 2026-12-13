import unittest
import numpy as np
import twin_scan as t


class TwinTests(unittest.TestCase):
    def test_matched(self):
        _, z = t.twin_inputs(4, 123, 240, False)
        for name in ("sensed", "clean"):
            self.assertTrue(np.any(z[name][::2] != z[name][1::2]))
        np.testing.assert_allclose(
            z["sensed"] - z["clean"],
            np.repeat((z["sensed"] - z["clean"])[::2], 2, axis=0),
        )
        self.assertLess(abs(z["z0"]).max(), 1e-12)
        self.assertTrue(np.all(np.linalg.norm(z["p0"], axis=(1, 2)) > 0.01))
        np.testing.assert_allclose(
            z["p0"][:, :, :2][::2], -z["p0"][:, :, :2][1::2], atol=1e-10
        )
        np.testing.assert_allclose(z["strain"], -z["p0"], atol=1e-10)
        np.testing.assert_array_equal(
            z["initial"], np.broadcast_to(t.t.s.IDENTITY, z["initial"].shape)
        )
        np.testing.assert_array_equal(z["at_zero"][::2], z["at_zero"][1::2])

    def test_features_require_no_truth(self):
        rng = np.random.default_rng(32)
        y = rng.normal(size=(6, 10, 3, 6))
        side = np.tile([1.0, -1.0], 3)
        for m, n in (("pose", 0), ("plastic", 57), ("task", 2), ("forecast", 2)):
            w = rng.normal(size=(181, n)) * 1e-7
            x = t.observation(m, y, side, w)
            np.testing.assert_array_equal(
                x, t.observation(m, y, side, w, np.full((6, 19, 3), np.nan))
            )
            self.assertTrue(np.isfinite(x).all())


if __name__ == "__main__":
    unittest.main()
