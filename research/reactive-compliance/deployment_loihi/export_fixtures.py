"""Rebuild deterministic gauge playback from the adjacent numerical study."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[2] / "numeric-rigidlink/research/reactive-compliance"


def export(holdout):
    from experiments import episode, placements

    base = dict(id=0, phase=0.0, s=0.90, f=0.0, R=14.0)
    inner = dict(
        id=182, s=0.910930271816, f=-0.350877331421, phase=1.77076374109, R=7.7422502687
    )
    # Largest command discrepancy across the 256 held-out gauge replays.
    worst = dict(
        id=80206,
        s=0.42248710536478173,
        R=9.216447818529586,
        f=0.5955836415163254,
        phase=0.6417325161215796,
    )
    cases = dict(
        clear=base, mid=dict(base, s=0.60), distal=base, inner=inner, worst=worst
    )
    if holdout:
        from replay import circuit, compare, stimulus

        cases = {
            str(c["id"] + 80000): dict(c, id=c["id"] + 80000)
            for c in placements(61035, 256)
        }
    data = {}
    for name, case in cases.items():
        trace = np.zeros((600, 64))
        rhythm = np.zeros((600, 8))
        ring = np.zeros((2400, 120), np.uint8)
        _, z, ref, _ = next(
            episode(
                case,
                methods=["ei"],
                empty=name == "clear",
                trace=trace,
                spiking=True,
                events=ring,
                rhythm=rhythm,
            )
        )
        rng = np.random.default_rng(29134 + case["id"])
        noise = rng.normal(0, 0.04, (600, 6))
        if case["id"] >= 10000:
            noise -= rng.normal(0, 0.04, (4, 600, 6)).mean(axis=0)
        fields = dict(
            phase=case["phase"],
            gauges=z[:, :6] - ref[:, :6] + noise,
            residual=z[:, 76],
            release=z[:, 75],
            rhythm=rhythm,
            ring=ring,
            reflex=trace[:, :32].astype(np.uint8),
        )
        if holdout:
            metrics, _ = compare(fields, circuit.run(stimulus(fields)))
            data[name] = metrics
            continue
        for field, values in fields.items():
            data[name + "_" + field] = values
    if holdout:
        # Check independent study counts before reporting mapping differences.
        with (STUDY / "results/spike_holdout.csv").open() as f:
            expected = {
                r["id"]: int(r["cells"])
                for r in csv.DictReader(f)
                if r["method"] == "ei" and r["stress"] == "lif"
            }
        if len(data) != 256 or expected != {
            k: v["study_reflex_spikes"] for k, v in data.items()
        }:
            raise RuntimeError("Reference mismatch against study holdout results")
        dest = ROOT / "build"
        dest.mkdir(exist_ok=True)
        (dest / "holdout.json").write_text(json.dumps(data, indent=2) + "\n")
        err = [m["max_command_error_mm"] for m in data.values()]
        print(
            len(err),
            "placements,",
            sum(m["differing_bins"] == 0 for m in data.values()),
            "exact rasters. Peak command error [median, p95, max] (mm)",
            np.percentile(err, [50, 95, 100]),
            "pooled RMS (mm)",
            np.sqrt(np.mean([m["rms_command_error_mm"] ** 2 for m in data.values()])),
        )
    else:
        np.savez_compressed(ROOT / "fixtures.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--holdout", action="store_true", help="Score 256 held-out replays"
    )
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(STUDY))
    with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmp:
        work = Path(tmp) / "research/study"
        (work / "build").mkdir(parents=True)
        assets = Path(tmp) / "assets"
        assets.mkdir()
        shutil.copy(STUDY.parents[1] / "assets/taper_arm_geometry_joint.csv", assets)
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(STUDY / "arm.cpp"),
                "-o",
                str(work / "build/arm.so"),
            ],
            check=True,
        )
        os.chdir(work)
        try:
            export(args.holdout)
        finally:
            os.chdir(ROOT)
