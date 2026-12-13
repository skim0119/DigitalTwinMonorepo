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
        reference = np.array([free.step(i, 0, free.zero, None)[7:10] for i in range(N)])
    np.savez_compressed(
        "build/" + case + ".npz",
        shapes=shapes,
        reference=reference,
        center=center,
        force=rows[:, :, 6],
        payout=rows[:, :, 16],
        spikes=np.stack([z["reference_spikes"], z["spikes"]]),
    )


if __name__ == "__main__":
    for case in ["distal_93", "middle_42"]:
        collect(Path(sys.argv[1]), case)
