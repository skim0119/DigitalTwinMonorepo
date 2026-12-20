"""Run the unchanged Pi HTTP contract with twin hardware and synthetic poses."""
import configparser
import json
from pathlib import Path

from experiment_runner.runner import Experiments, write_json
from experiment_runner.server import handler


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


def motor_mapping(config_path):
    config = configparser.ConfigParser()
    with Path(config_path).open() as stream:
        config.read_file(stream)
    mapping = tuple(map(int, config["actuation"]["motors"].split(",")))
    if sorted(mapping) != list(range(6)):
        raise ValueError("Experiment mapping must list motors 0 through 5 once")
    return mapping


def upload_handler(runner, config_path, *, keep_runs):
    mapping = motor_mapping(config_path)
    return handler(runner, mapping, keep_runs=keep_runs,
                   prune_eligible=lambda run: run.get("auto_prune") is True)
