"""Offline tests for both the workstation and Pi. No twin or motor imports required."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
from uuid import uuid4

import numpy as np

from cylinder_r20 import registration
from playback import Playback
import rig
from tip_feedback import Tracker, settings


class Clock:
    now = 10**10

    def monotonic_ns(self):
        return self.now

    def sleep(self, delay):
        self.now += round(delay * 1e9)


def profile():
    cfg = rig.profile()
    cfg.update(registration([[0, 0, 106], [-27, 0, -53], [27, 0, -53]], 8))
    cfg.update(point_tip=True, marker_links={"arm_tip": 19}, target_limit_kgf=rig.POINT_TARGET,
               trip_kgf=rig.pins()["max_force_kgf"], slew_kgf_s=1, rounds=1, goals=[[1, 0, 90]])
    bodies = dict(arm_base=[0, 0, 0, 0, 0, 0, 1], arm_tip=[0, 0, -.25],
                  arm_cyl_r20=[.1, 0, -.2, 0, 0, 0, 1])
    trial = dict(start=0, hold=100, release=160, stop=230, operator_review=True,
                 uuid=str(uuid4()), goal_id=str(uuid4()), repetition=1, goal=cfg["goals"][0])
    plan = dict(ticks=[0], reference_mm=[[0, 0, -250]]*230,
                jacobian=[(100*np.eye(3, 6)).tolist()], settings=settings(.45, .15, .3))
    return dict(schema=rig.POINT_PID, session=str(uuid4()), setup=str(uuid4()),
                mapping=rig.motor_order(), rate=60, units="kgf_motor_order", config=cfg,
                snapshot=dict(bodies=bodies), geometry=rig.geometry(bodies, cfg),
                targets=[[.1]*6]*230, trials=[trial], feedback=plan)


class TestTracking(TestCase):
    def test_dropout_and_release(self):
        job = profile()
        ctrl = Mock()
        ctrl.status.return_value = [(.1, 0, 0)]*6
        ctrl.tightening_steps.return_value = 0
        runner = Playback(job, ctrl, lambda: job["geometry"], lambda: None, Clock())
        runner.read_tip = lambda: (None if 25 <= ctrl.command.call_count < 60
                                   else [-100, 0, -250], .01)
        self.assertEqual(runner.execute(), "complete")
        rows = [x for x in runner.log if x["sample"] is not None]
        self.assertGreater(rows[20]["correction_kgf"][0], .14)
        self.assertIsNone(rows[45]["tip_error_mm"])
        self.assertLess(rows[59]["correction_kgf"][0], .001)
        self.assertGreater(rows[85]["correction_kgf"][0], .1)
        for row in rows:
            self.assertLessEqual(max(map(abs, row["correction_kgf"])), .150001)
            if row["sample"] >= 160:
                self.assertEqual(row["target_kgf"], row["nominal_kgf"])
        ctrl.stop.assert_called_once()

    def test_capture_time_bounds_and_stale_frames(self):
        job = profile()
        plan = job["feedback"]
        plan["reference_mm"] = [[k, 0, 0] for k in range(230)]
        law = Tracker(plan, 230, job["trials"][0], 3.5)
        row = np.array([3.5, 0., .1, .1, .1, .1])
        out, log = law.update(12, row, [10, 0, 0], 2/60, 1/60)
        np.testing.assert_allclose(log["tip_error_mm"], 0)
        out, _ = law.update(13, row, [-10, 10, 0], 0, 1/60)
        np.testing.assert_allclose(out, row)
        for age in [.12, -.1]:
            _, info = law.update(14, row, [0, 0, 0], age, 1/60)
            self.assertIsNone(info["tip_error_mm"])
        with self.assertRaises(ValueError):
            Tracker(plan, 231, job["trials"][0], 3.5)
        with self.assertRaises(ValueError):
            settings(.2, .4, .1)

    def test_mocap_gap(self):
        import pi_run
        job = profile()
        m = SimpleNamespace(error=None, frames=[dict(
            monotonic_ns=0, bodies=job["snapshot"]["bodies"])])
        tip, _ = pi_run.tracking_sample(m, job["config"])
        np.testing.assert_allclose(tip, job["geometry"]["markers_mm"]["arm_tip"])
        del m.frames[0]["bodies"]["arm_tip"]
        self.assertIsNone(pi_run.tracking_sample(m, job["config"])[0])
