"""Regression checks for the arm-v2 fitter."""

import unittest

import numpy as np

from fitting.arm_v2_data import tip_weights


class ArmV2Tests(unittest.TestCase):
    def test_repeat_masks_use_inclusive_ns_and_minimum(self):
        from fitting.arm_v2_data import observation_weights

        stamps = 1796706386406177356 + np.arange(5, dtype=np.int64)
        windows = [
            dict(
                start_ns=int(stamps[1]),
                end_inclusive_ns=int(stamps[3]),
                action="exclude",
            ),
            dict(
                start_ns=int(stamps[2]),
                end_inclusive_ns=int(stamps[4]),
                action="downweight",
            ),
        ]
        np.testing.assert_array_equal(
            observation_weights(stamps, windows, 0.25), [1.0, 0.0, 0.0, 0.0, 0.25]
        )

    def test_independent_body_freeze(self):
        from fitting.arm_v2_data import body_updates

        xyz = np.array([[1, 2, 3], [1, 2, 3], [1, 2, 3], [2, 2, 3]])
        q = np.array([[0, 0, 0, 1]] * 2 + [[1, 0, 0, 0]] * 2)
        np.testing.assert_array_equal(body_updates(xyz, q), [True, False, True, True])

    def test_mask_endpoints_are_independent_integer_nanoseconds(self):
        start = 1796706386406177356
        stamps = start + np.arange(5, dtype=np.int64)
        masks = dict(
            tip_position=dict(
                intervals=[dict(start_ns=start, end_inclusive_ns=start + 1)]
            ),
            tip_quaternion=[
                dict(start_ns=start + 1, end_exclusive_ns=start + 3, action="exclude"),
                dict(start_ns=start + 3, end_exclusive_ns=None, action="downweight"),
            ],
        )
        pos, ori = tip_weights(stamps, masks, 0.25)
        np.testing.assert_array_equal(pos, [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(ori, [1, 0, 0, 0.25, 0.25])
