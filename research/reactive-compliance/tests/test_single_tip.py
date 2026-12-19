import unittest
import numpy as np
from single_tip import select


class TestSingleTip(unittest.TestCase):
    def test_rigid_requires_paired_named_bodies(self):
        from collections import Counter, deque
        from types import SimpleNamespace as NS
        from single_tip import RigidTip
        from tip_filter import TipFilter

        m = RigidTip.__new__(RigidTip)
        rows = []
        m.mocap_log = rows.append
        m.stats, m.history, m.observations = Counter(), deque(), deque()
        m.stamp = m.last = m.slip = None
        m.filter, m.samples = TipFilter(), 0
        def body(name, z):
            return NS(name=name, pose=NS(position=NS(x=.1, y=.22, z=z),
                                         orientation=NS(x=0., y=0., z=0., w=1.)))
        base, tip, link = body("arm_base", 1.), body("arm_tip", .737), body("arm_L3", .72)
        def frame(i, bodies):
            m.reference(NS(header=NS(frame_id="world", stamp=NS(sec=7, nanosec=i*16000000)),
                           poses=bodies))
        for i in range(5):
            frame(i, [base, link, tip])
        self.assertEqual(m.samples, 5)
        self.assertEqual(len(rows[-1]["bodies"]), 3)
        np.testing.assert_allclose(m.xyz, [0, 0, -263])
        for i, bodies in enumerate(([base, link], [tip], [base, tip, tip],
                                    [base, body("arm_tip", np.nan)]), 5):
            frame(i, bodies)
            self.assertIsNone(m.observations[-1]["raw_mm"])
        self.assertEqual(m.stats["valid"], 5)
        self.assertEqual(m.samples, 0)

    def test_dropped_body_label_at_start(self):
        from single_tip import tracked_tip
        from tip_filter import TipFilter
        tip = [-9.,121.,-224.]
        pts = [tip, [-30.,33.,-182.], [0.,42.,-158.], [-17.,73.,-141.]] * 2
        l3 = np.array([-17.,29.,-118.])
        np.testing.assert_allclose(tracked_tip(pts,0,l3,TipFilter(),1),tip)
        self.assertIsNone(tracked_tip(pts+[[25.,0.,-221.]]*2,0,l3,TipFilter(),1))

    def test_body_log_and_cloud(self):
        import base64
        from collections import Counter, deque
        from types import SimpleNamespace as NS
        from single_tip import Marker
        from tip_filter import TipFilter

        records = []
        marker = Marker.__new__(Marker)
        marker.has_l3 = False
        marker.mocap_log = records.append
        marker.stats, marker.history, marker.observations = Counter(), deque(), deque()
        marker.stamp = marker.last = marker.slip = None
        marker.filter, marker.samples = TipFilter(), 0
        header = NS(frame_id="world", stamp=NS(sec=7, nanosec=12))
        def body(name, z):
            return NS(name=name, pose=NS(position=NS(x=0., y=0., z=z),
                                         orientation=NS(x=0., y=0., z=0., w=1.)))
        marker.reference(NS(header=header, poses=[body("arm_base",1.), body("arm_L3",.82)]))
        marker.reference(NS(header=header, poses=[body("arm_base",1.), body("arm_L2",.88),body("arm_L3",.82),
                                                body("arm_cam1",np.nan),body("other",.5)]))
        points = np.array([[0.,0.,.73],[0.,0.,.82],[0.,0.,.73]],dtype="<f4")
        marker.cloud(NS(header=header, height=1, width=3, point_step=12, is_bigendian=False,
                        data=points.tobytes(), fields=[NS(name=k,offset=i*4,datatype=7)
                                                     for i,k in enumerate("xyz")]))
        first, poses, cloud = records
        self.assertEqual(first["bodies"][1]["name"], "arm_L3")
        self.assertEqual([b["name"] for b in poses["bodies"]], ["arm_base","arm_L2","arm_L3","arm_cam1"])
        self.assertIsNone(poses["bodies"][3]["position_m"][2])
        self.assertEqual(poses["stamp"], cloud["base_stamp"])
        self.assertEqual(base64.b64decode(cloud["xyz_m_f32le_b64"]), points.tobytes())
        np.testing.assert_allclose(marker.xyz, [0,0,-270], atol=.001)

    def test_tip_crosses_above_link(self):
        from single_tip import tracked_tip
        from tip_filter import TipFilter
        tracker = TipFilter()
        l3 = np.array([0., -40., -180.])
        for i in range(100):
            tip = np.array([0., -129., -200.+.45*i])
            cloud = np.array([l3, tip, [5.,-20.,-190.], tip])
            t = i*5000000
            obs = tracked_tip(cloud, 0, l3, tracker, t)
            np.testing.assert_allclose(obs, tip)
            tracker.update(t,obs)
        self.assertIsNone(tracked_tip([l3,l3],0,l3,tracker,t+5000000))
        self.assertIsNone(tracked_tip([l3,tip],0,l3,tracker,t+5000000))
        result = tracked_tip([tip,tip,[8,-125,-240],[8,-125,-240]],0,None,tracker,t+5000000)
        np.testing.assert_allclose(result,tip)
        result = tracked_tip([tip,tip,[10,0,-180],[10,0,-180]],0,
                             np.array([-11,39,-175]),tracker,t+5000000)
        np.testing.assert_allclose(result,tip)

    def test_gate(self):
        base = np.array([200, 300, 1274])
        tip = np.array([0, 37, -275])
        points = base + np.array([tip, tip, [0, 0, -120], [1000, 100, -550]])
        np.testing.assert_allclose(select(points, base), tip)
        self.assertIsNone(select([], base))
        self.assertIsNone(select(points[2:], base))
        self.assertIsNone(select(points, base, tip + 20))
        self.assertIsNone(select(np.vstack([points, base + tip + 12]), base))

    def test_slip(self):
        from single_tip import SlipGate

        gate = SlipGate()
        start = np.zeros(3)
        previous = np.array([-1.0, 0, 0])

        def check(x, t):
            return gate.confirm(
                previous, start, 0, np.array([x, 0.0, 0.0]), t * 1000000
            )

        for x, t in [(-9, 20), (25, 40), (10, 140)]:
            self.assertFalse(check(x, t))
        self.assertFalse(check(8, 20))
        self.assertFalse(check(16, 24))
        self.assertEqual(
            [check(8 + i, 32 + 5 * i) for i in range(5)], [False] * 4 + [True]
        )
        self.assertFalse(check(9, 55))
        self.assertFalse(check(9, 55))
        self.assertEqual(gate.pending, [])

    def test_continuous_slip(self):
        from single_tip import SlipGate

        def follow(samples):
            gate = SlipGate()
            return [
                gate.confirm(
                    np.array([-1.0, 0, 0]),
                    np.zeros(3),
                    0,
                    np.array([x, 0.0, 0.0]),
                    t * 1000000,
                )
                for t, x in samples
            ]

        self.assertEqual(
            follow([(40, 10), (50, 13), (100, 16), (130, 32), (145, 39)]),
            [False] * 4 + [True],
        )
        for bad in [
            [(40, 10), (45, 11), (50, 12), (55, 13), (60, 35)],
            [(40, 10), (45, 11), (50, 12), (55, 13), (60, 8)],
            [(40, 10), (45, 11), (50, 12), (55, 13), (180, 17)],
            [(40 + i * 5, 10) for i in range(8)],
        ]:
            self.assertFalse(any(follow(bad)))

    def test_heading_gap(self):
        from collections import deque
        from single_tip import retain_heading

        history = deque()
        for ms in (0, 5, 10, 57):
            retain_heading(history, ms * 1000000, None)
        self.assertEqual([t for t, _ in history], [10000000, 57000000])
        retain_heading(history, 130000000, None)
        self.assertEqual(len(history), 1)


class TestFilter(unittest.TestCase):
    def test_dropout(self):
        from tip_filter import TipFilter

        f = TipFilter()
        f.update(0, np.zeros(3))
        self.assertIsNone(f.update(10_000_000, None))
        for t in [100, 105, 110, 115]:
            self.assertIsNone(f.update(t * 1000000, np.array([30.0, 0, 0])))
            self.assertEqual(f.stamp, 0)
        np.testing.assert_allclose(
            f.update(120000000, np.array([30.0, 0, 0])), [30, 0, 0]
        )
        self.assertTrue(f.recovered)
        self.assertIsNone(f.update(370000000, np.zeros(3)))
        self.assertEqual(f.stamp, 120000000)

    def test_outlier(self):
        from tip_filter import TipFilter

        f = TipFilter()
        f.update(0, np.zeros(3))
        self.assertIsNone(f.update(30000000, np.array([15.0, 0, 0])))
        np.testing.assert_allclose(f.update(35000000, np.zeros(3)), 0)
        self.assertIsNone(f.update(35000000, np.zeros(3)))
        self.assertIsNone(f.update(40000000, np.full(3, np.nan)))

    def test_constant_velocity(self):
        from tip_filter import TipFilter

        f = TipFilter()
        for i in range(100):
            y = f.update(i * 5000000, np.array([i * 1.5, 0.0, 0.0]))
        np.testing.assert_allclose(y, [148.5, 0, 0], atol=0.1)


class TestWindow(unittest.TestCase):
    def test_extended(self):
        tip = [101, 66, -195]
        pts = [tip, tip, [0, 0, -130]]
        self.assertIsNone(select(pts, 0))
        np.testing.assert_allclose(select(pts, 0, extended=True), tip)
        self.assertIsNone(select(pts + [[20, 0, -220]], 0, extended=True))


class TestRigidStartup(unittest.TestCase):
    def test_warmup_then_loss(self):
        from unittest.mock import Mock, patch
        import marker_circle as mc

        marker = Mock(last=1., stats={})
        def trial(rig, gain, laps):
            self.assertEqual(rig.stamp, 12)
            rig.spin(.025)
        with patch.object(mc, 'RigidTip', return_value=marker), patch.object(
            mc.time, 'monotonic', side_effect=[1., 1., 1.30, 1.31, 1.31, 1.60]
        ):
            # Fresh acquisition after an isolated first frame, then loss.
            def poll():
                if marker.poll.call_count == 2:
                    marker.last = 1.31
                    return 12, np.ones(4), np.zeros(3)
                return None
            marker.poll.side_effect = poll
            with self.assertRaisesRegex(RuntimeError, "Single marker lost"):
                mc.track(Mock(), None, rigid_tip=True, run_trial=trial)
            self.assertEqual(marker.poll.call_count, 3)

    def test_no_motion_on_startup_timeout(self):
        from unittest.mock import Mock, patch
        import marker_circle as mc

        marker, trial = Mock(last=1.), Mock()
        marker.poll.return_value = None
        with patch.object(mc, 'RigidTip', return_value=marker), patch.object(
            mc.time, 'monotonic', side_effect=[1., 1., 5.1]
        ):
            with self.assertRaisesRegex(RuntimeError, "startup timeout"):
                mc.track(Mock(), None, rigid_tip=True, run_trial=trial)
        trial.assert_not_called()
