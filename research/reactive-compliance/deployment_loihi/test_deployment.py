"""Portable acceptance tests, no chip, motors or numerical solver required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import circuit
from replay import CASES, check_timing, compare, fixture, preflight, recorded, stimulus


class DeploymentTests(unittest.TestCase):
    def test_allocate(self):
        info = preflight()
        self.assertEqual((info["chips"], info["cores"]), (1, 5))
        self.assertEqual(
            sum(r["compartments"][0] for r in info["resources"].values()), 184
        )

    def test_study(self):
        for name in CASES:
            with self.subTest(name=name):
                d = fixture(name)
                metrics, signals = compare(d, circuit.run(stimulus(d)))
                self.assertEqual(metrics["cpg_spikes"], 120)
                self.assertEqual(signals["shortening_mm"].shape, (2400, 6))
                if name == "worst":
                    self.assertEqual(metrics["differing_bins"], 53)
                    self.assertEqual(metrics["first_difference"], [232, 2])
                    self.assertAlmostEqual(
                        metrics["max_command_error_mm"], 0.14587314635
                    )
                else:
                    self.assertEqual(metrics["differing_bins"], 0)
                    self.assertLess(metrics["max_command_error_mm"], 1e-12)

    def test_single_start_and_missing_spike(self):
        raw = circuit.run(np.zeros(19 * circuit.LAP))
        check_timing(raw)
        self.assertEqual(raw.sum(), 20 * 120)
        raw[circuit.START, 0] = 0
        with self.assertRaises(AssertionError):
            check_timing(raw)

    def test_csv_alignment(self):
        d = fixture("inner")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.csv"
            rows = np.column_stack((np.arange(600), d["gauges"]))
            np.savetxt(str(path), rows, delimiter=",")
            inp = recorded(path, float(d["phase"]))
            np.testing.assert_allclose(stimulus(inp), stimulus(d), atol=1e-12)
            rows[10, 0] = 9
            np.savetxt(str(path), rows, delimiter=",")
            with self.assertRaises(ValueError):
                recorded(path, 0.0)

    def test_sign_switch_and_bounds(self):
        q = circuit.Q
        tail = (q * (4095 - circuit.U_DECAY) + 2048) // 4096
        np.testing.assert_array_equal(
            circuit.encode([1.0, -1.0, 0.0]), [[q, 0], [-tail, q], [0, -tail]]
        )
        for x in (np.inf, np.nan, -16384 / q, 16384 / q):
            with self.assertRaises(ValueError):
                circuit.encode([x])
        raw = circuit.run(np.tile([16383 / q, -16383 / q], 35))
        check_timing(raw)
        self.assertTrue(raw[:, 120:132].any() and raw[:, 132:144].any())

    @patch.object(circuit, "HAS_NXSDK", False)
    def test_no_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "NxSDK"):
            circuit.run(np.zeros(1), "hardware")


if __name__ == "__main__":
    unittest.main()
