"""Check that a downloaded session drives the same frames without Viser."""

import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import warp as wp
from environment import Asset, colliders, scene_data
from instrumentation import Plant
from simulation import build_simulation
from spirob.config import load_config
from spirob.paths import CONFIGS, ROOT
from spirob.twin_config import load_settings, motor_mapping
from twin_batch import rollout
from viewer.replay import ReplayDownload


def download(replay, assets):
    client = MagicMock()
    replay.pending.put(client)
    replay.process(scene_data(assets))
    return json.loads(client.send_file_download.call_args.args[1])


class ReplayTest(unittest.TestCase):
    def test_chunked_export_and_overflow(self):
        replay = ReplayDownload(MagicMock(), {})
        replay.MAX_FRAMES = 4097
        for i in range(replay.MAX_FRAMES):
            replay.record(i, [1.5] * 6)
        rows = download(replay, [])["frames"]
        self.assertEqual(rows, [[i] + [1.5] * 6 for i in range(4097)])
        replay.record(4097, [0] * 6)
        self.assertFalse(replay.data)
        self.assertTrue(replay.button.disabled)
        replay.reset()
        replay.record(0, [0] * 6)
        self.assertEqual(download(replay, [])["frames"], [[0] * 7])

    def test_delayed_motors_with_scene(self):
        settings = load_settings(Path(__file__).resolve().parents[1] / "settings.json")
        settings["motor"]["backlash_steps"] = 5
        mapping = motor_mapping(
            ROOT.parent / "experiment-runner/experiment_runner/config.ini"
        )
        assets = [Asset("Obstacle", "Box", visible=False, position_mm=(24, 0, -180))]
        for model in ("digital-twin", "digital-twin-routed"):
            with self.subTest(model=model), wp.ScopedDevice("cpu"):
                cfg = load_config(CONFIGS / f"{model}.json")
                # The deliberately overlapping contact needs finer XPBD integration.
                if model.endswith("routed"):
                    cfg["solver"]["substeps"] = 64
                robot = build_simulation(cfg, scene_objects=colliders(assets))
                plant = Plant(robot, settings["motor"], mapping)
                replay = ReplayDownload(
                    MagicMock(), cfg, settings=settings, mapping=mapping
                )
                expected = []
                for t, position in [
                    (10, 0),
                    (10.02, 30),
                    (10.05, 50),
                    (10.1, 20),
                    (10.2, 0),
                ]:
                    steps = [0, position, 0, 0, 0, 0]
                    loads = plant.advance(t, steps)
                    replay.record(t, steps)
                    poses = robot.state_0.body_q.numpy()[robot.body_indices].copy()
                    expected.append((poses, loads))
                case = download(replay, assets)
                samples = list(rollout(case))
                self.assertEqual(len(samples), len(expected))
                for sample, (poses, loads) in zip(samples, expected):
                    np.testing.assert_allclose(sample["links"], poses, atol=1e-6)
                    np.testing.assert_allclose(sample["true_kgf"], loads, atol=1e-6)
                self.assertIn("arm_tip", samples[-1]["markers"])
                final = list(rollout(case, final_only=True))
                self.assertEqual(len(final), 1)
                np.testing.assert_allclose(
                    final[0]["tip_m"], samples[-1]["tip_m"], atol=1e-6
                )

    def test_standalone_records_ramped_commands_and_resets(self):
        cfg = load_config(CONFIGS / "digital-twin.json")
        replay = ReplayDownload(MagicMock(), cfg)
        replay.record(0, np.ones(6))
        replay.reset()
        with wp.ScopedDevice("cpu"):
            robot = build_simulation(cfg)
            for target in (1, 2, 0):
                robot.advance_frame(np.full(6, target))
                replay.record(robot.sim_time, robot.applied_tensions)
            result = list(rollout(download(replay, [])))
            self.assertEqual(len(result), 3)
            np.testing.assert_allclose(
                result[-1]["links"],
                robot.state_0.body_q.numpy()[robot.body_indices],
                atol=1e-6,
            )
