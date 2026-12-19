import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import manage


class ConfigurationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.profile = manage.read_json(manage.DEFAULT_PROFILE)

    def save(self, profile):
        path = self.folder / "settings.json"
        path.write_text(json.dumps(profile))
        return path

    def test_existing_profile_and_command_overrides(self):
        del self.profile["runtime"]
        path = self.save(self.profile)
        resolved, recordings = manage.resolve_profile(path, {
            "TWIN_CONFIG": "configs/digital-twin-routed.json",
            "TWIN_DEVICE": "cuda:0",
        })
        self.assertEqual(resolved["runtime"]["model_config"], "configs/digital-twin-routed.json")
        self.assertEqual(resolved["runtime"]["device"], "cuda:0")
        self.assertEqual(resolved["runtime"]["ports"],
                         manage.read_json(manage.DEFAULT_PROFILE)["runtime"]["ports"])
        self.assertEqual(recordings, manage.ROOT / "data/digital-twin/runs")

    def test_invalid_ports_and_recording_location(self):
        self.profile["runtime"]["ports"]["monitor"] = self.profile["runtime"]["ports"]["viewer"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            manage.resolve_profile(self.save(self.profile), {})
        self.profile = manage.read_json(manage.DEFAULT_PROFILE)
        self.profile["runtime"]["recordings_dir"] = str(self.folder)
        with self.assertRaisesRegex(ValueError, "under the repository"):
            manage.resolve_profile(self.save(self.profile), {})
        self.profile = manage.read_json(manage.DEFAULT_PROFILE)
        self.profile["runtime"]["experiment_keep_runs"] = -1
        with self.assertRaisesRegex(ValueError, "experiment_keep_runs"):
            manage.resolve_profile(self.save(self.profile), {})

    def test_start_resolves_profile_and_recreates_container(self):
        self.profile["runtime"]["ports"]["monitor"] = 18020
        self.profile["load_cell"]["latency_s"] = 0.17
        path = self.save(self.profile)
        calls = []
        real_run = subprocess.run

        def run(command, **kwargs):
            if command[:2] == ["git", "check-ignore"]:
                return real_run(command, **kwargs)
            calls.append((command, kwargs))
            return subprocess.CompletedProcess(command, 0)

        with patch.object(manage, "GENERATED", self.folder / "generated"), \
                patch.object(manage.subprocess, "run", side_effect=run):
            manage.start({"TWIN_SETTINGS": str(path), "TWIN_DEVICE": "cuda:0"})
            effective = json.loads((self.folder / "generated/settings.json").read_text())
        command, options = calls[0]
        self.assertIn("--force-recreate", command)
        self.assertIn(str(manage.TWIN / "gpu.yaml"), command)
        self.assertEqual(options["env"]["TWIN_PORT_MONITOR"], "18020")
        self.assertEqual(effective["load_cell"]["latency_s"], 0.17)
        self.assertEqual(effective["runtime"]["device"], "cuda:0")


if __name__ == "__main__":
    unittest.main()
