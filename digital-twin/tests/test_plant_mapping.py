import sys
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / 'digital-twin', ROOT / 'numeric-rigidlink', ROOT / 'experiment-runner'):
    sys.path.insert(0, str(path))

from twin.experiment import motor_mapping
from twin.plant import Plant
from spirob.data import NEWTONS_PER_KGF


class PlantMappingTest(unittest.TestCase):
    def test_each_motor_uses_the_experiment_tendon_and_returns_its_load(self):
        mapping = motor_mapping(ROOT / 'experiment-runner/experiment_runner/config.ini')
        self.assertEqual(mapping, (0, 2, 3, 5, 4, 1))
        settings = {'command_delay_s': 0, 'backlash_steps': 0,
                    'steps_per_mm': 200, 'force_kgf_per_step': 0.002}
        for tendon, motor in enumerate(mapping):
            with self.subTest(tendon=tendon + 1, motor=motor):
                robot = SimpleNamespace(applied_tensions=None, advance_frame=lambda: None)
                shared = SimpleNamespace(lock=threading.RLock())
                plant = Plant(robot, shared, settings, mapping)
                status = [(0, 100 if i == motor else 0, 0) for i in range(6)]
                plant.advance(1, status)
                expected = np.zeros(6)
                expected[tendon] = 0.2 * NEWTONS_PER_KGF
                np.testing.assert_allclose(robot.applied_tensions, expected)
                expected_load = np.zeros(6)
                expected_load[motor] = 0.2
                np.testing.assert_allclose(shared.true_kgf, expected_load)


if __name__ == '__main__':
    unittest.main()
