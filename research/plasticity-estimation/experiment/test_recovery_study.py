import unittest
from unittest.mock import patch
import tempfile, json
from pathlib import Path
import numpy as np
from experiment.test_guarded_cycles import Fake
from experiment.recovery_study import BASE, CycleGuard, record, schedule, score


class RecoveryTest(unittest.TestCase):
    def test_design(self):
        for block in (1, 2):
            steps = schedule(block)
            prior = BASE
            keys = set()
            for name, d, u in steps:
                self.assertLessEqual(np.max(abs(u - prior)) / d, 0.30001)
                self.assertLessEqual(u.max(), 1.0)
                self.assertLessEqual(np.sum(u > BASE), 1)
                if name.endswith("_rise"):
                    keys.add((u.argmax(), u.max(), round((u.max() - 0.1) / d, 2)))
                if name.endswith("_recover"):
                    self.assertEqual(d, 180 if "_p100_" in name else 90)
                    np.testing.assert_array_equal(u, BASE)
                prior = u
            self.assertEqual(len(keys), 8)

    def test_record(self):
        rig = Fake()
        with patch("time.monotonic", side_effect=lambda: rig.now):
            record(rig, schedule(1), False, cycles=CycleGuard())
        self.assertEqual(rig.events[-1]["kind"], "complete")
        np.testing.assert_allclose(rig.commands[-1][1], BASE)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log"
            with p.open("w") as f:
                for r in rig.events:
                    f.write(json.dumps(r) + "\n")
            self.assertTrue(score(p, 1))
            with p.open("a") as f:
                f.write('{"kind":"abort"}\n')
            self.assertFalse(score(p, 1))


class ThreeMarkerTest(unittest.TestCase):
    def test_recovery(self):
        from experiment.recovery_study import ThreeMarkerGuard

        rig = Fake()
        log = rig.log

        def three(e):
            if e["kind"] == "arm_poses":
                e["bodies"].pop(2)
            log(e)

        rig.log = three
        with patch("time.monotonic", side_effect=lambda: rig.now):
            record(
                rig,
                schedule(1)[:5] + schedule(1)[-1:],
                False,
                cycles=ThreeMarkerGuard(),
            )
        np.testing.assert_allclose(rig.commands[-1][1], BASE)
        self.assertEqual(rig.events[-1]["kind"], "complete")

    def test_geometry(self):
        from experiment.recovery_study import ThreeMarkerGuard
        from scipy.spatial.transform import Rotation

        g = ThreeMarkerGuard()
        a = np.array(
            [
                [0, 0, 0, 0, 0, 0, 1],
                [0, 0, -0.057, 0, 0, 0, 1],
                [-0.028, 0.012, -0.2495, 0, 0, 0, 1],
            ]
        )
        g.geometry(a)
        for i in [0, 1, 2]:
            b = a.copy()
            b[i, 3:] = Rotation.from_euler("z", 27, degrees=True).as_quat()
            with self.assertRaises(RuntimeError):
                g.geometry(b)
        a[2, 2] += 0.0045
        with self.assertRaises(RuntimeError):
            g.geometry(a)
        with self.assertRaises(RuntimeError):
            g.update(dict(bodies=[]), 0)
        with self.assertRaises(RuntimeError):
            g.update(dict(bodies=[dict(name="arm_L3")]), 0)
