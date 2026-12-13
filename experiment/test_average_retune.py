import unittest

import numpy as np

from experiment.average_retune import bins, degrees, intervals, phase_clock, quality, quaternion_mean


class RepeatTests(unittest.TestCase):
    def test_loss_and_reacquisition(self):
        t = np.arange(100)/100
        p = np.column_stack((t*.01, t*0, t*0))
        q = np.tile([0., 0., 0., 1.], (len(t),1))
        p[30:50] = p[29]
        q[70] = [0., 0., 1., 0.]
        pw, qw = quality(t, p, q)
        self.assertTrue(np.all(pw[29:51] == 0))
        self.assertEqual(qw[70], 0)
        self.assertEqual(qw[68], .25)
        self.assertEqual(pw[70], 1)
        stamps = np.arange(len(t), dtype=np.int64)+1796706386406177356
        lost = [w for w in intervals(stamps, pw) if w['action'] == 'exclude']
        self.assertEqual(lost[0]['end_inclusive_ns'], int(stamps[50]))

    def test_antipodal_and_missing(self):
        q = np.array([[1.,0,0,0],[-1.,0,0,0],[0.,0,0,1.]])
        v = (q[:,:,None]*q[:,None,:]).reshape(-1,16)
        mean, support = bins(v, np.array([1.,.25,0.]), np.array([0,0,1]), 2)
        np.testing.assert_allclose(support, [.625,0])
        self.assertEqual(degrees(quaternion_mean(mean)[0], q[0]), 0)

    def test_phase_alignment(self):
        t = np.array([.1,1.01,1.25,2.02])
        clock, _ = phase_clock(t, np.array(['a','a','b','b']), [('a',1,None),('b',1,None)])
        np.testing.assert_allclose(clock[[1,3]], [1,2])
