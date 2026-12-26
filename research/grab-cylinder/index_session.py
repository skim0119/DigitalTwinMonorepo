"""Derive experiment and timing tables without writing to a verified archive."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import rig


def nearest(times, queries):
    """Return zero-based row and signed stream-minus-command offset in ms."""
    times = np.array(times, dtype=np.int64)
    if not len(times):
        return [("", "")] * len(queries)
    order = times.argsort(kind="stable")
    times = times[order]
    q = np.array(queries, dtype=np.int64)
    b = np.searchsorted(times, q)
    a = np.maximum(0, b - 1)
    b = np.minimum(len(times) - 1, b)
    near = np.where(abs(times[a] - q) <= abs(times[b] - q), a, b)
    return list(zip(order[near], (times[near] - q) * 1e-6))


def read(path):
    if path.exists():
        with path.open() as f:
            for line in f:
                yield json.loads(line)


def index(folder, root=rig.ROOT / "data/grab-cylinder/index"):
    job = json.loads((folder / "job.json").read_text())
    report = json.loads((folder / "summary.json").read_text())
    cfg = job["config"]
    result = root / rig.identity(job["session"])
    result.mkdir(parents=True, exist_ok=True)
    control = list(read(folder / "controls.jsonl"))
    timestamps = [r["monotonic_ns"] for r in control]
    streams = {}
    for name in ("mocap", "auxiliary"):
        streams[name] = [r["monotonic_ns"] for r in read(folder / (name + ".jsonl"))]
    for camera in cfg["cameras"]:
        name = camera["name"]
        frames = folder / name / "frames.csv"
        if frames.exists():
            with frames.open() as f:
                streams[name] = [int(r["monotonic_ns"]) for r in csv.DictReader(f)]
    with (result / "alignment.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "control_row",
                "monotonic_ns",
                "trial",
                "phase",
                *(col for name in streams for col in (name + "_row", name + "_dt_ms")),
            ]
        )
        joins = [nearest(times, timestamps) for times in streams.values()]
        for i, r in enumerate(control):
            out.writerow(
                [
                    i,
                    timestamps[i],
                    r["trial"],
                    r["phase"],
                    *(v for pairs in joins for v in pairs[i]),
                ]
            )
    with (result / "trials.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "session",
                "setup",
                "run",
                "mode",
                "status",
                "cylinder",
                "radius_mm",
                "length_mm",
                "goal",
                "round",
                "winding",
                "axial_mm",
                "angle_deg",
                "predicted_turn_deg",
                "predicted_wrap",
                "command_rows",
                "tension_rmse_kgf",
                "archive",
                "angle_convention",
            ]
        )
        for row in read(folder / "trials.jsonl"):
            errors = [
                np.subtract(r["target_kgf"], r["measured_kgf"])
                for r in control
                if r["trial"] == row["uuid"]
            ]
            pred = row["predicted"]
            out.writerow(
                [
                    job["session"],
                    job["setup"],
                    row["uuid"],
                    report["mode"],
                    row["status"],
                    cfg["cylinder"],
                    rig.radius(cfg["cylinder"]),
                    cfg["length_mm"],
                    row["goal_id"],
                    row["repetition"],
                    *row["goal"],
                    pred.get("min_turn_deg"),
                    pred.get("wrapped"),
                    len(errors),
                    np.sqrt(np.mean(np.square(errors))) if errors else "",
                    folder,
                    pred.get("angle_convention", "acute_0_90"),
                ]
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(index(parser.parse_args().folder))
