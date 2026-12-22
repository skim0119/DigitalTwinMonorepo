"""Run with numeric-rigidlink on PYTHONPATH. --export writes synthetic poses."""

import ctypes as ct
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from simulation import build_simulation
from spirob.config import load_config
from spirob.paths import CONFIGS, ROOT

DATA = ROOT.parent / "data/plasticity-estimation/final-transfer"


def original(initial, rows):
    fit = np.load(DATA / "coefficients.npz")
    m, p = (np.ascontiguousarray(fit[k], dtype=float) for k in ("VFPm", "VFPp"))
    assert (m.size, p.size, initial.size) == (1150, 73, 92)
    assert rows.shape == (len(rows), 25) and len(rows)
    assert all(a.dtype == np.float64 and a.flags.c_contiguous for a in (initial, rows))
    assert np.all((initial[-2:] >= 0) & (initial[-2:] < 20))
    with TemporaryDirectory() as tmp:
        src = ROOT / "research/plasticity-estimation/final_transfer/bend.cpp"
        so = Path(tmp) / "original.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(src),
                "-o",
                str(so),
            ],
            check=True,
        )
        run = ct.CDLL(str(so)).run
    ptr = ct.c_void_p
    run.argtypes = [ptr] * 3 + [ct.c_int, ptr, ptr, ct.c_int, ct.c_double] + [ptr] * 4
    run.restype = None
    output, network = np.empty(4), np.zeros(33)
    body = np.empty((len(rows), 20, 7))
    diag = np.empty((len(rows), 20))
    start = time.perf_counter()
    run(
        m.ctypes.data,
        initial.ctypes.data,
        rows.ctypes.data,
        len(rows),
        p.ctypes.data,
        network.ctypes.data,
        0,
        240.0,
        output.ctypes.data,
        None,
        body.ctypes.data,
        diag.ctypes.data,
    )
    print("original seconds", time.perf_counter() - start)
    if np.isfinite(output).all():
        print("marker RMSE mm/deg", output)
    return body


def compare(actual, expected):
    distance = np.linalg.norm(actual[..., :3] * 1000 - expected[..., :3], axis=-1)
    a, b = actual[..., 3:], expected[..., 3:]
    chord = np.minimum(np.linalg.norm(a - b, axis=-1), np.linalg.norm(a + b, axis=-1))
    print(
        "tip RMS, all-link max mm",
        np.sqrt(np.mean(distance[:, -1] ** 2)),
        distance.max(),
        "max orientation deg",
        np.degrees(4 * np.arcsin(chord.max() / 2)),
    )
    assert distance.max() < 0.001 and chord.max() < 1e-6


def frames():
    rows = np.zeros((3601, 25))
    rows[:, 0] = np.cumsum(np.r_[0.0, np.full(3600, 1 / 60)])
    loads = 4 + 4 * np.sin(rows[1:, :1] * np.arange(1, 7) * 0.7)
    rows[1:, 1:7] = loads[:, [0, 1, 5, 2, 4, 3]]
    return rows, loads


def benchmark(arm, loads):
    result = np.empty((len(loads), 20, 7))
    start = time.perf_counter()
    for poses, forces in zip(result, loads):
        arm.applied_tensions = forces
        arm.advance_frame()
        poses[:] = arm.state_0.body_q.numpy()
        poses[:, :3] = arm.link_endpoints(poses)
    elapsed = time.perf_counter() - start
    print(
        "seconds, fps, realtime", elapsed, len(loads) / elapsed, arm.sim_time / elapsed
    )
    return result


if __name__ == "__main__":
    rows, loads = frames()
    if "--compare" in sys.argv:
        actual = np.load(sys.argv[-1])
    else:
        robot = build_simulation(load_config(CONFIGS / "vfp.json"))
        actual = benchmark(robot, loads)
        if "--export" in sys.argv:
            np.save(sys.argv[-1], actual)
            sys.exit()
    trial = np.load(DATA / "trial.npz")
    initial = trial["init"].copy()
    initial[:76] = np.tile([0, 0, 0, 1], 19)
    compare(actual, original(initial, rows)[1:])
    if "--compare" not in sys.argv:
        initial, rows = trial["init"], trial["rows"]
        expected = original(initial, rows)
        robot.initialize(initial[:76].reshape(19, 4), rows[0, 1:7])
        actual = np.empty_like(expected)
        start = time.perf_counter()
        for pose, row, dt in zip(actual, rows, np.diff(rows[:, 0], prepend=rows[0, 0])):
            robot.integrate(row[1:7], dt)
            pose[:] = robot.ends
        print(len(rows), "samples in seconds", time.perf_counter() - start)
        compare(actual, expected)
