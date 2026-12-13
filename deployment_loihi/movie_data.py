"""Replay quant.py --challenge --chip records without contacting the board."""

import ctypes as ct
from pathlib import Path
import sys
import numpy as np
from arm_client import N, plant, CENTERS
from types import SimpleNamespace


def collect(folder, case):
    path = folder / (case + ".npz")
    if not path.exists():
        raise FileNotFoundError(path)
    z = np.load(path)
    center = CENTERS[case.split("_")[0]]
    shapes = np.zeros((3, N, 21, 4))
    rows = np.empty((3, N, 17))
    for j, key in enumerate([None, "reference", "data"]):
        with plant() as arm:
            get = arm.lib.shape
            get.argtypes = [ct.c_void_p, ct.c_void_p]
            get.restype = None
            for i in range(N):
                record = None
                if key:
                    a = z[key][i]
                    record = SimpleNamespace(
                        source_sequence=i, output=a[10:16], payout_mm=a[16]
                    )
                rows[j, i] = arm.step(i, 0, arm.zero, center, record)
                get(arm.p, shapes[j, i].ctypes.data)
            if key:
                np.testing.assert_array_equal(rows[j], z[key])
    np.testing.assert_array_equal(shapes[:, :, -1, :3], rows[:, :, 7:10])
    with plant() as free:
        events = np.empty((4 * N, 120), dtype=np.uint8)
        xy = np.empty((N, 2))
        movement = free.lib.movement
        movement.argtypes = [ct.c_void_p] * 3
        movement.restype = None
        movement(free.p, events.ctypes.data, xy.ctypes.data)
        reference = np.array([free.step(i, 0, free.zero, None)[7:10] for i in range(N)])
    # Check that the shared CPG and each recorded reflex payout recover
    # all six tendon commands in each panel, including the hardware run.
    angle = np.arange(6) * np.pi / 3
    bend = xy @ np.stack([np.cos(angle), np.sin(angle)])
    payout = rows[:, :, 16:17]
    cmd = 2 + 13 * bend - 0.5 * (abs(payout) + payout * bend)
    np.testing.assert_allclose(rows[:, :, 10:16], cmd, rtol=0, atol=1e-12)
    np.savez_compressed(
        "build/" + case + ".npz",
        shapes=shapes,
        movement=events,
        reference=reference,
        center=center,
        force=rows[:, :, 6],
        payout=rows[:, :, 16],
        spikes=np.stack([z["reference_spikes"], z["spikes"]]),
    )


if __name__ == "__main__":
    for case in ["distal_93", "middle_42"]:
        collect(Path(sys.argv[1]), case)
