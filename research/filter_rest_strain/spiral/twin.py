"""Replay measured forces with the fitted model, starting from straight and zero rest strain."""

import csv
import gzip
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study import HZ, plant, rotation_log
from replay_recording import NATIVE_TO_MODEL, MODEL_TO_BASE_YAW
from protocol import UPLOAD_TO_NATIVE

SECTIONS = [slice(0, 2), slice(2, 10), slice(10, 19)]
TO_MATERIAL = Rotation.from_euler("x", np.pi).inv() * Rotation.from_euler(
    "z", MODEL_TO_BASE_YAW
)


def section_bend(v):
    angles = np.degrees(TO_MATERIAL.apply(v))[:, :2]
    return [angles[s].mean(axis=0) for s in SECTIONS]


def measured_loads():
    with gzip.open("recording.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    last = float(rows[-1]["elapsed_s"])
    t = np.arange(0.5, np.floor(last * 2) / 2 + 0.01, 0.5)
    grid = np.arange(round(t[-1] * HZ)) / HZ
    loads = np.zeros((len(grid), 6))
    for ch, model in enumerate(NATIVE_TO_MODEL[UPLOAD_TO_NATIVE], 1):
        pairs = [
            (float(r[f"tendon_{ch}_sample_s"]), float(r[f"tendon_{ch}_load_kgf"]))
            for r in rows
            if r[f"tendon_{ch}_load_kgf"]
        ]
        times, force = np.array(pairs).T
        ix = np.maximum(0, np.searchsorted(times, grid, side="right") - 1)
        if np.max(abs(grid - times[ix])) > 0.5:
            raise ValueError("stale force sample")
        loads[:, model] = force[ix] * 9.80665
    return t, np.split(loads, len(t))


def main():
    t, blocks = measured_loads()
    arm = plant()
    elastic = []
    rest = []
    for block in blocks:
        arm.advance_frame(block)
        elastic.append(section_bend(arm.material.strain))
        rest.append(section_bend(rotation_log(arm.material.reference)))
    np.savez_compressed("twin.npz", t=t, elastic=elastic, rest=rest)


if __name__ == "__main__":
    main()
