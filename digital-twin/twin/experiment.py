"""Run the unchanged Pi HTTP contract with twin hardware and synthetic poses."""
import json

from experiment_runner.runner import Experiments, write_json
from experiment_runner.server import handler
from spirob.twin_config import motor_mapping


class TwinExperiments(Experiments):
    def __init__(self, root, hardware, metadata):
        super().__init__(root, hardware)
        self.metadata = metadata

    def submit(self, *args, **kwargs):
        runs = super().submit(*args, **kwargs)
        for run in runs:
            with self.lock:
                self.runs[run["id"]]["simulated"] = True
                # Only new simulated uploads opt in to automatic retention;
                # never discard recordings created before this feature.
                self.runs[run["id"]]["auto_prune"] = True
                write_json(self.root / run["id"] / "run.json", self.runs[run["id"]])
                run["simulated"] = True
            path = self.root / run["id"] / "twin.json"
            path.write_text(json.dumps(self.metadata, indent=2, allow_nan=False) + "\n")
        return runs


def upload_handler(runner, config_path, *, keep_runs):
    mapping = motor_mapping(config_path)
    return handler(runner, mapping, keep_runs=keep_runs,
                   prune_eligible=lambda run: run.get("auto_prune") is True)
