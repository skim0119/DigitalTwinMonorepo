"""Offline data preparation. The solver consumes measured loads in newtons."""

from pathlib import Path

import numpy as np

from fitting.arm_v2_data import MODEL_TO_BASE_YAW, load_run
from spirob.data import parse_experiment


def displacement(positions):
    return np.linalg.norm(positions - positions[0], axis=1)


def load_trials(
    path, cfg, duration=None, reduced=0.25, yaw=MODEL_TO_BASE_YAW, include_repeats=False
):
    path = Path(path)
    if path.is_file():
        files = [path]
    else:
        files = sorted(path.glob("run*.csv")) + sorted(
            f for f in path.glob("gentle-*.csv") if not f.name.endswith(".mask.csv")
        )
        if include_repeats:
            files += sorted(path.glob("repeats/round*/run*.csv"))
        if not files:
            files = sorted(path.rglob("cycle_*.csv"))
    if not files:
        raise ValueError(f"No recording CSVs in {path}")
    arms = []
    cycles = {}
    for f in files:
        with f.open(encoding="utf-8-sig") as stream:
            header = stream.readline()
        if "motor_0_load_kgf" in header:
            run = load_run(f, cfg, reduced, yaw)
            run["name"] = str(f.relative_to(path.parent if path.is_file() else path))
            arms.append(run)
        else:
            cycles.setdefault(f.parent, []).append(f)
    if arms and cycles:
        raise ValueError("Use a single recording format per fit")
    for directory, group in cycles.items():
        # Carry motion and material history through all cycles of one run.
        segments = []
        start = 0.0
        for f in group:
            data = f.read_bytes()
            force = parse_experiment(data, 6, maximum=None)
            times, tip = read_tip(data)
            t = np.union1d(times, force[:, 0])
            loads = np.column_stack(
                [np.interp(t, force[:, 0], ch) for ch in force[:, 1:].T]
            )
            observed = np.searchsorted(t, times)
            xyz = np.zeros((len(t), 3))
            xyz[observed] = tip
            w = np.zeros(len(t))
            w[observed] = 1.0
            segments.append(np.column_stack((t + start, loads, xyz, w)))
            start += t[-1] + 1 / 60
        raw = np.vstack(segments)
        xyz = raw[:, 7:10]
        w = raw[:, -1]
        xyz[:, 0] = 1000 * np.linalg.norm(xyz - xyz[np.argmax(w)], axis=1)
        xyz[:, 1:] = 0
        n = cfg["robot"].get("links", 20)
        arms.append(
            dict(
                name=group[0].name if len(group) == 1 else str(directory),
                markers=["tip"],
                initial=np.zeros((n - 1, 3)),
                indices=np.array([n - 1]),
                offset=np.zeros((1, 3)),
                mount=np.array([[0, 0, 0, 1]]),
                pos=xyz[:, None, :],
                ori=np.tile([0, 0, 0, 1], (len(raw), 1, 1)),
                weights=np.column_stack((w / w.sum(), 0 * w))[:, None, :],
                radial=True,
                time=raw[:, 0],
                loads=raw[:, 1:7],
            )
        )
    for r in arms:
        if duration is not None:
            keep = r["time"] <= duration
            for key in ["time", "loads", "pos", "ori", "weights"]:
                r[key] = r[key][keep]
        if len(r["time"]) < 2 or r["weights"].sum() <= 0:
            raise ValueError(f"No usable samples for {r['name']}")
        r["clipped"] = int(np.count_nonzero((r["loads"] < 0) | (r["loads"] > 50)))
        r["loads"] = np.clip(r["loads"], 0.0, 50.0)
    return arms


def read_tip(content: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Return times (N,) and base-relative tip positions (N, 3), in seconds and meters."""
    import csv
    import io

    rows = []
    for row in csv.DictReader(io.StringIO(content.decode("utf-8-sig"))):
        if row["body"] == "arm_tip":
            rows.append(
                [
                    float(row[field])
                    for field in ("cycle_elapsed_s", "x_m", "y_m", "z_m")
                ]
            )
    values = np.asarray(rows)
    if (
        len(rows) < 2
        or not np.isfinite(values).all()
        or values[0, 0] < 0
        or np.any(np.diff(values[:, 0]) <= 0)
    ):
        raise ValueError(
            "Tip positions need finite, strictly increasing nonnegative cycle times"
        )
    return values[:, 0], values[:, 1:]
