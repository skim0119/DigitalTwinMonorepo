"""Offline tests for command construction and forward reachability."""

import unittest

import numpy as np

from path_rollout import HZ, REST, STEP, SUB, controls, run, unpack
from pathway import closings, measure, primitives, relief, route_cost
from plant import COEFFICIENTS
from posture import held
from rig import POINT_SLEW, POINT_TARGET, RATE


class PathTest(unittest.TestCase):
    def test_all_primitives_within_limits(self):
        for sign in (-1, 1):
            for prefix in primitives(sign):
                for suffix in closings(sign):
                    path = np.vstack([prefix, suffix, [*suffix[-1,:6], 2]])
                    kgf, ends = controls(path)
                    self.assertEqual(ends[-1], len(kgf))
                    self.assertEqual(ends[-1]-ends[-2], 2*HZ)
                    self.assertLessEqual(kgf.max(), POINT_TARGET)
                    self.assertGreaterEqual(kgf.min(), 0)
                    self.assertLessEqual(np.abs(np.diff(np.vstack([REST, kgf]), axis=0)).max()*HZ,
                                         POINT_SLEW+1e-10)
                    steps = kgf[SUB-1::SUB]/STEP
                    np.testing.assert_allclose(steps, np.rint(steps), atol=1e-10)
                    self.assertEqual(len(steps)*HZ, len(kgf)*RATE)

    def test_invalid_command(self):
        for x in (3.0, 3.5):
            kgf, _ = controls([[x]*6+[.5]])
            np.testing.assert_allclose(kgf[-1], x)
            self.assertLessEqual(abs(np.diff(kgf, axis=0)).max()*HZ, 1.0+1e-10)
        for x in (-.01, 3.51, np.nan, np.inf):
            with self.assertRaises(ValueError):
                controls([[x]*6+[.5]])

    def test_refinement_retains_eight_second_hold(self):
        for sign in (-1, 1):
            close = next(closings(sign))
            path = np.vstack([next(primitives(sign)), close, [*close[-1,:6], 8]])
            for p in relief(path, 5, sign):
                kgf, ends = controls(p)
                self.assertEqual(ends[-1]-ends[-2], 8*HZ)
                self.assertEqual(np.ptp(kgf[-8*HZ:], axis=0).max(), 0)

    def test_whole_path_and_final_window(self):
        t = dict(xyz=np.zeros((HZ*2, 20, 3)), ticks=np.arange(1,HZ*2+1),
                 turn=np.full(HZ*2, -190.), links=np.full(HZ*2, 4),
                 gap=np.full(HZ*2,-.2), sep=np.full(HZ*2,1.))
        goal = t["xyz"][-1]
        self.assertTrue(held(measure(t, -1, goal)))
        self.assertFalse(held(measure(t, 1, goal)))
        guide = np.tile(goal, (4,1,1))
        before = route_cost(t, guide, goal, -1)
        t["gap"][0] = -.7
        self.assertFalse(held(measure(t, -1, goal)))
        self.assertGreater(route_cost(t, guide, goal, -1), before)
        t["gap"][0] = 0
        t["turn"][-HZ] = -179
        self.assertFalse(held(measure(t, -1, goal)))

    @unittest.skipUnless(COEFFICIENTS.exists(), "Requires VFP")
    def test_same_preloaded_state_and_replay(self):
        cfg = dict(cylinder="arm_cyl_16mm",length_mm=180)
        geom = dict(center_mm=[10,66,-105],axis=[1.,0.,0.])
        paths = [[[.25,.1,.1,.1,.1,.1,.2]], [[.1,.1,.24,.1,.1,.1,.25]]]
        joint = run(cfg, geom, paths)
        for path, blob in zip(paths, joint["traces"], strict=True):
            one = run(cfg, geom, [path], full=True)
            a, b = unpack(blob), unpack(one["traces"][0])
            for k,v in unpack(one["state"]).items():
                np.testing.assert_array_equal(v, unpack(joint["state"])[k])
            np.testing.assert_array_equal(a["xyz"], b["xyz"][a["ticks"]-1])
            np.testing.assert_array_equal(a["gap"], b["gap"])


if __name__ == "__main__":
    unittest.main()
