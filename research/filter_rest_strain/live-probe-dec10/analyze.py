"""Fit first-pull data once, or score a second recording with frozen coefficients."""

import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from replay_recording import BODIES, MODEL_TO_BASE_YAW, NATIVE_TO_MODEL
from study import HZ, STATIONS, identify, plant, replay, marker_rms

UPLOAD_TO_MODEL = NATIVE_TO_MODEL[[0, 2, 3, 5, 4, 1]]


def read(path):
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))

    def col(k):
        return np.array([float(r[k]) if r[k] else np.nan for r in rows])

    t = col("elapsed_s")
    stamps = np.array([int(r["ros_stamp_ns"]) for r in rows])
    grid = 1 + np.arange(20 * HZ) / HZ
    forces = np.zeros((len(grid), 6))
    for ch, model in enumerate(UPLOAD_TO_MODEL, 1):
        ft = col(f"tendon_{ch}_sample_s")
        fv = col(f"tendon_{ch}_load_kgf")
        valid = np.isfinite(ft) & np.isfinite(fv)
        ft, fv = ft[valid], fv[valid]
        ix = np.searchsorted(ft, grid, side="right") - 1
        assert ix.min() >= 0 and np.max(grid - ft[ix]) < 0.5
        forces[:, model] = fv[ix] * 9.80665

    def xyz(body):
        return np.column_stack([col(f"{body}_{a}_m") for a in "xyz"])

    base = xyz("arm_base")
    q = np.column_stack([col(f"arm_base_q{a}") for a in "xyzw"])
    sample_times = 1 + np.arange(1, 41) / 2
    measured, origins, stations = [], [], []
    for body, station in zip(BODIES, STATIONS):
        if f"{body}_x_m" not in rows[0]:
            continue
        pos = xyz(body)
        valid = np.isfinite(np.column_stack([q, base, pos])).all(1)
        tt = t[valid]
        tf = (
            Rotation.from_euler("z", -MODEL_TO_BASE_YAW)
            * Rotation.from_quat(q[valid]).inv()
        )
        p = tf.apply(pos[valid] - base[valid]) * 1000
        origin = np.median(p[(tt >= 0.5) & (tt <= 1)], axis=0)
        ix = np.array([np.argmin(abs(tt - s)) for s in sample_times])
        assert np.max(abs(tt[ix] - sample_times)) < 0.12 and np.isfinite(origin).all()
        measured.append(p[ix])
        origins.append(origin)
        stations.append(station)
    assert -1 in stations
    return (
        np.split(forces, 40),
        np.stack(measured, axis=1),
        np.array(origins),
        stations,
        stamps[0] / 1e9 - t[0],
    )


def plot(measured, predictions):
    import matplotlib.pyplot as plt

    times = 1 + np.arange(1, 41) / 2
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharex=True)
    for i, (axis, label) in enumerate(zip(axes, "xyz")):
        for name, series, color in zip(
            ["Mocap", "Zero reference", "Filtered"],
            [measured, *predictions],
            ["#222222", "#bc8248", "#16798a"],
        ):
            axis.plot(times, series[:, -1, i], label=name, color=color)
        axis.axvspan(3, 14, color="#eef2f5", zorder=-1)
        axis.set(title=f"Tip {label}", xlabel="Elapsed time (s)")
    axes[0].set_ylabel("Displacement (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.suptitle("Held-out tendon 3 probe  ·  shading marks pull and return to preload")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig("held-out.png", dpi=150)
    plt.close(fig)


def main():
    blocks, obs, origin, stations, start = read("first.csv.gz")
    neutral = plant().ends[stations] * 1000
    if sys.argv[1] == "fit":
        est, sd = identify(blocks, obs - origin + neutral, stations, 1.0)
        with open("frozen.json", "x") as f:
            json.dump(
                dict(coeff_deg=est[-1].tolist(), sd_deg=sd.tolist(), stations=stations),
                f,
                indent=2,
            )
        print(
            "first peak tip mm",
            np.linalg.norm((obs - origin)[:, -1], axis=1).max(),
            "estimate",
            est[-1],
            "SD",
            sd,
        )
        return
    frozen = json.loads(Path("frozen.json").read_text())
    test, actual, initial, test_stations, start2 = read("second.csv.gz")
    assert stations == test_stations == frozen["stations"]
    gap = start2 - start - 20
    assert gap >= 0
    print(
        "gap s",
        gap,
        "peak tip mm",
        np.linalg.norm((actual - initial)[:, -1], axis=1).max(),
    )
    predictions = []
    for name, coeff in [("zero", None), ("filtered", frozen["coeff_deg"])]:
        arm = plant(coeff)
        replay(arm, blocks, stations)
        arm.advance_frame(np.tile(blocks[-1][-1], (round(gap * HZ), 1)))
        baseline = arm.ends[stations].copy() * 1000
        delta = replay(arm, test, stations) - baseline
        predictions.append(delta)
        errors = delta - (actual - initial)
        print(
            name,
            "3D RMS mm",
            marker_rms(errors),
            "release RMS",
            marker_rms(errors[26:]),
        )
    plot(actual - initial, predictions)
    print(
        "hold",
        marker_rms(actual - initial),
        "release",
        marker_rms((actual - initial)[26:]),
    )


if __name__ == "__main__":
    main()
