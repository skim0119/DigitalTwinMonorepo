"""Extract masked tip displacements and replay measured tensions in Case 13."""
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/transfer-learning"
DRIVE = Path("/Volumes/SG2T/ICML-Spirob-data/wole-body-kinematics")
sys.path.insert(0, str(ROOT / "numeric-rigidlink/research/neural_material"))
import engine


def extract(row):
    with np.load(DRIVE / row["recording"] / "samples.npz") as z:
        assert list(z["body_names"][[0, -1]]) == ["arm_base", "arm_tip"]
        active = np.isfinite(z["sample"])
        valid = z["pose_valid"][:, [0, -1]].all(1) & active
        start = np.flatnonzero(valid)[0]
        use = active & (np.arange(len(active)) >= start)
        time = (z["monotonic_ns"][use] - z["monotonic_ns"][start]) * 1e-9
        force = z["measured_kgf"][use]
        p = z["world_m_xyzw"][valid]
    assert np.isfinite(force).all() and (np.diff(time) > 0).all()
    base = Rotation.from_quat(p[:, 0, 3:]) * Rotation.from_euler("z", 90, degrees=True)
    xyz = base.inv().apply(p[:, -1, :3] - p[:, 0, :3]) * 1000
    # Approximate the initial shape with a uniform small bend per joint.
    x, y, _ = xyz[0] / (1000 * (engine.MODEL[:19] @ np.arange(19)))
    q = Rotation.from_rotvec([y, -x, 0]).as_quat()
    trial = engine.Trial.__new__(engine.Trial)
    trial.init = engine.flatten(np.tile(q, 19), np.tile([0, 0, 0, 0, 0, 0, 1], 2), 18, 18)
    # The wrapper discards the initial row. Duplicate it at zero elapsed time.
    trial.rows = np.zeros((len(time) + 1, 25))
    trial.rows[1:, 0] = time
    trial.rows[:, [13, 14, 15, 22, 23, 24]] = 1
    # Case 13 guide order, from fitting/arm_v2_data.py (native motor order).
    predictions = []
    for gain in (0.8, 1., 1.2):
        trial.rows[1:, 1:7] = force[:, [0, 2, 1, 3, 4, 5]] * (9.80665 * gain)
        trial.rows[0] = trial.rows[1]
        _, trace = trial.rollout("frozen", np.zeros(33))
        predictions.append(trace[:, 1, :3] - trace[0, 1, :3])
    history = [force - force[0]]
    for tau in (.15, 1.5):
        smooth = history[0].copy()
        for i, decay in enumerate(np.exp(-np.diff(time) / tau), 1):
            smooth[i] += decay * (smooth[i-1] - smooth[i])
        history.append(smooth)
    feat = np.column_stack([*history, np.maximum.accumulate(history[0], axis=0),
                            np.tile(xyz[0] / 100, (len(time), 1))])
    keep = valid[use]
    return np.column_stack([feat[keep], *(a[keep] for a in predictions), xyz - xyz[0]])


if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    rows = []
    for suffix in ("5579af95", "150", "random100-3f04aa"):
        with (DRIVE / f"trajectory_report_{suffix}.csv").open() as f:
            rows.extend(csv.DictReader(f))
    assert len(set(r["session"] for r in rows)) == len(rows) == 420
    assert [float(r["cap_kgf"]) for r in rows[320:]] == np.repeat([.5, 1, 1.5, 2], 25).tolist()
    profiles = [json.loads((DRIVE / r["recording"] / "job.json").read_text())["targets"]
                for r in rows]
    assert len({np.asarray(p, float).tobytes() for p in profiles}) == 420
    with ThreadPoolExecutor(6) as pool:
        arrays = list(pool.map(extract, rows))
    assert all(np.isfinite(a).all() and len(a) > 1 for a in arrays)
    np.savez(DATA / "replay.npz", **dict(zip([r["session"] for r in rows], arrays)))
