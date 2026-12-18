"""Report fixed-parameter Newton replay errors on independent recordings."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from fitting.arm_v2_data import MODEL_TO_BASE_YAW
from fitting.batch import Batch
from fitting.observations import load_trials
from spirob.config import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--device")
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text()) if args.settings else {}
    cfg = load_config(args.config)
    if args.device:
        cfg["solver"]["device"] = args.device
    trials = load_trials(
        args.data,
        cfg,
        args.duration,
        settings.get("reduced_weight", 0.25),
        np.radians(settings.get("yaw_deg", np.degrees(MODEL_TO_BASE_YAW))),
    )
    with redirect_stdout(sys.stderr):
        batch = Batch(cfg, trials, 1)
        batch.launch([cfg])
        errors = batch.result()[0]
    result = {}
    for trial, sums in zip(trials, errors):
        row = {}
        for name, error, w in zip(trial["markers"], sums, trial["weights"].sum(axis=0)):
            row[name] = dict(
                position_mm=float(np.sqrt(error[0] / w[0])) if w[0] else None,
                orientation_deg=float(np.degrees(np.sqrt(error[1] / w[1])))
                if w[1]
                else None,
            )
        result[trial["name"]] = row
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
