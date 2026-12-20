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
