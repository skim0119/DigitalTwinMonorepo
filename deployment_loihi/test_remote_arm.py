"""Offline loopback. These tests never connect to a remote machine."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
from arm_client import simulate, NETWORK
from client_session import stream


def fake():
    brain = Mock()
    brain.start.return_value = dict(inputs=6, outputs=6)
    brain.start_logging.return_value = "mock"
    return brain


class Loopback(unittest.TestCase):
    def test_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            baseline = simulate("middle", "fast", folder)
            brain = fake()
            expected = np.load(folder / "middle-fast.npz")["input_N"]

            def step(values, sequence, timeout_ms):
                np.testing.assert_array_equal(values, expected[sequence])
                row = baseline[sequence]
                fields = dict(
                    sequence=sequence,
                    network_tick=sequence + 1,
                    source_sequence=sequence,
                    payout_mm=row[-1],
                    output=row[10:16].tolist(),
                )
                return SimpleNamespace(**fields, _asdict=lambda: fields)

            brain.step.side_effect = step
            data = simulate("middle", "closed", folder, brain, pace=False)
            np.testing.assert_array_equal(data, baseline)
            brain.load_network.assert_called_once_with(NETWORK)
            self.assertGreater(data[:, 6].max(), 1.0)
            self.assertEqual(brain.step.call_count, 600)
            brain.stop_logging.assert_called_once()
            brain.stop.assert_called_once()

    def test_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            brain = fake()
            brain.step.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                stream(
                    brain,
                    "recurrent_lif",
                    2,
                    lambda i: [0.0] * 6,
                    Mock(),
                    Path(tmp),
                    False,
                )
            brain.step.assert_called_once()
            brain.stop.assert_called_once()
            brain.stop_logging.assert_called_once()
            brain.close.assert_called_once()
            brain.shutdown.assert_not_called()
