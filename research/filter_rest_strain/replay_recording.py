"""Arm-v2 forward-validation CSV replay, with synchronized world-to-base registration."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from study import HZ, STATIONS, identify, marker_rms, plant, replay

BODIES = ("arm_L1", "arm_L3", "arm_tip")
# Fitter calibration from the arm-v2 recording pipeline, native index -> model index.
NATIVE_TO_MODEL = np.array([0, 2, 1, 3, 4, 5])
MODEL_TO_BASE_YAW = 1.7313427232190832


def read(path):
    poses = defaultdict(dict)
    times = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            stamp = int(row["ros_stamp_ns"])
            times[stamp] = float(row["elapsed_s"])
            poses[stamp][row["body"]] = row
    records = []
    for stamp, bodies in poses.items():
        if not all(name in bodies for name in ("arm_base", *BODIES)):
            continue
        base = bodies["arm_base"]
        xyz = np.array(
            [
                [float(bodies[name][f"{axis}_m"]) for axis in "xyz"]
                for name in ("arm_base", *BODIES)
            ]
        )
        base_q = Rotation.from_quat([float(base[f"q{axis}"]) for axis in "xyzw"])
        transform = Rotation.from_euler("z", -MODEL_TO_BASE_YAW) * base_q.inv()
        records.append((times[stamp], transform.apply(xyz[1:] - xyz[0]) * 1000))
    records.sort(key=lambda pair: pair[0])
    pose_t, poses = map(np.array, zip(*records))
    with path.with_suffix(".controls.csv").open() as stream:
        samples = defaultdict(list)
        for row in csv.DictReader(stream):
            native = int(row["tendon"].split("_")[1]) - 1
            samples[native].append((float(row["elapsed_s"]), float(row["load_kgf"])))
    # Use the native controller log and the most recent measurement at each substep.
    start = 1.0
    sim_t = start + np.arange(20 * HZ) / HZ
    loads = np.zeros((len(sim_t), 6))
    for native, model in enumerate(NATIVE_TO_MODEL):
        t, force = np.array(samples[native]).T
        i = np.searchsorted(t, sim_t, side="right") - 1
        if np.any(i < 0) or np.max(sim_t - t[i]) > 0.5:
            raise ValueError("Missing controller history")
        loads[:, model] = force[i] * 9.80665
    sample_t = start + np.arange(1, 41) / 2
    ix = np.array([np.argmin(abs(pose_t - t)) for t in sample_t])
    observed = poses[ix].copy()
    observed[abs(pose_t[ix] - sample_t) > 0.12] = np.nan
    origin = np.median(poses[(pose_t >= 0.5) & (pose_t <= start)], axis=0)
    neutral = plant().ends[STATIONS] * 1000
    return np.split(loads, 40), observed - origin + neutral


def plot_tip(path, obs, predictions, split, output):
    import matplotlib.pyplot as plt

    times = 1 + np.arange(1, len(obs) + 1) / 2
    origin = plant().ends[-1] * 1000
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharex=True)
    labels = ["Measured", "Zero reference", "Estimated reference"]
    for axis, (ax, component) in enumerate(zip(axes, "xyz")):
        for series, label, color in zip(
            [obs, *predictions], labels, ["#24292e", "#aaa6a0", "#087c80"]
        ):
            ax.plot(
                times,
                series[:, -1, axis] - origin[axis],
                label=label,
                color=color,
                linewidth=2,
            )
        ax.axvspan(times[split - 1], times[-1], color="#e9eef5", zorder=-1)
        ax.set(xlabel="Elapsed time (s)", title=f"Tip {component} displacement")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Displacement (mm)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False
    )
    fig.suptitle(
        f"{path.parent.name}, {path.stem}  ·  Shading marks the held-out forecast"
    )
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main(path, plot=None):
    blocks, obs = read(path)
    split = 20
    estimates, sd = identify(blocks[:split], obs[:split], STATIONS, 1.0)
    print(path, "coefficients deg", estimates[-1], "conditional SD deg", sd)
    last = obs[:split][np.isfinite(obs[:split]).all(axis=(1, 2))][-1]
    print("last pose held-out RMS mm", marker_rms(obs[split:] - last))
    predictions = []
    for name, coeff in [("zero", None), ("filtered", estimates[-1])]:
        predicted = replay(plant(coeff), blocks, STATIONS)
        predictions.append(predicted)
        errors = predicted - obs
        print(
            name,
            "assimilation RMS mm",
            marker_rms(errors[:split]),
            "held-out RMS mm",
            marker_rms(errors[split:]),
        )

    if plot:
        plot_tip(path, obs, predictions, split, plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="+")
    np.set_printoptions(precision=3)
    parser.add_argument(
        "--plot", type=Path, help="Save a tip displacement plot for one recording"
    )
    args = parser.parse_args()
    if args.plot and len(args.recording) != 1:
        parser.error("--plot takes one recording")
    for path in args.recording:
        main(path, args.plot)
