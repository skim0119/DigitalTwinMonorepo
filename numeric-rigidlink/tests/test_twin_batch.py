"""Run the numerical entry points with the interactive dependencies disabled."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from spirob.paths import ROOT


class BatchTest(unittest.TestCase):
    def test_tendon_csv_with_scene_and_no_viewer(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            commands = directory / "commands.csv"
            commands.write_text(
                "time_s,tendon_1,tendon_2,tendon_3,tendon_4,tendon_5,tendon_6\n"
                "0,0,0,0,0,0,0\n0.05,1,0,0,0,0,0\n"
            )
            scene = directory / "scene.json"
            scene.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "objects": [
                            {
                                "name": "post",
                                "kind": "Box",
                                "position_mm": [35, 0, -180],
                            }
                        ],
                    }
                )
            )
            options = ["--config", "configs/digital-twin.json", "--scene", scene]
            script = """import sys, runpy
for name in ('viser', 'viewer', 'twin', 'control_core', 'experiment_runner'):
    sys.modules[name] = None
runpy.run_path(sys.argv.pop(1), run_name='__main__')
"""

            def run(*args):
                subprocess.run(
                    [sys.executable, "-c", script, *args],
                    cwd=ROOT,
                    stdout=subprocess.DEVNULL,
                    check=True,
                )

            run(
                "run.py",
                *options,
                "--input",
                commands,
                "--no-states",
                "--no-plots",
                "--output",
                directory,
            )
            self.assertFalse(list(directory.glob("*.png")))
            with (directory / "linear.csv").open() as stream:
                expected = list(csv.reader(stream))[-1]
            run(
                "twin_batch.py",
                *options,
                "--tendons",
                commands,
                commands,
                "--final-only",
                "--output",
                directory / "batch",
            )
            paths = list((directory / "batch").glob("*.jsonl"))
            self.assertEqual(len(paths), 2)
            for path in paths:
                sample = json.loads(path.read_text())
                np.testing.assert_allclose(
                    sample["tip_m"], np.array(expected[1:4], float), atol=1e-6
                )
                self.assertAlmostEqual(sample["time_s"], 0.05)
