"""Six repeats of the circle controller's radial direction law with a breathing radius."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
CYCLE = 24
PREFIX = 6
REPEATS = 6
UPLOAD_TO_NATIVE = [0, 2, 3, 5, 4, 1]


def commands():
    gain = np.array(
        json.loads((ROOT / "research/circle-control/calibration.json").read_text())[
            "gain_mm_per_kgf"
        ]
    )[:2]
    direction = gain / np.linalg.norm(gain, axis=0)
    t = np.arange(10 * (PREFIX + CYCLE * REPEATS + 12) + 1) / 10
    local = (t - PREFIX) % CYCLE
    radius = np.where(
        (t >= PREFIX) & (t < PREFIX + CYCLE * REPEATS) & (local < 20),
        np.sin(np.pi * local / 20) ** 2,
        0,
    )
    angle = 2 * np.pi * local / 10
    align = np.column_stack([np.cos(angle), np.sin(angle)]) @ direction
    native = 0.1 + 0.5 * radius[:, None] * np.maximum(align, 0) ** 3
    assert native.max() <= 0.61 and np.max(abs(np.diff(native, axis=0))) * 10 < 0.55
    return t, native[:, UPLOAD_TO_NATIVE]


if __name__ == "__main__":
    t, u = commands()
    np.savetxt(
        "actuation.csv",
        np.column_stack([t, u]),
        delimiter=",",
        fmt="%.5f",
        header="time_s," + ",".join("tendon_" + str(i) for i in range(1, 7)),
        comments="",
    )
    print(
        "duration, peak kgf, peak slew kgf/s",
        t[-1],
        u.max(),
        abs(np.diff(u, axis=0)).max() * 10,
    )
