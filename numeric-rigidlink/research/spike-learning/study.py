"""Simulated phase-dependent compliance. Run from this directory after make."""

import csv
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import numpy as np

lib = ct.CDLL("./build/model.so")
p = ct.c_void_p
lib.run.argtypes = [p, p, p, ct.c_int, ct.c_int, p, p, p]
geom = np.ascontiguousarray(
    np.loadtxt(
        "../../assets/taper_arm_geometry_joint.csv",
        delimiter=",",
        skiprows=2,
        usecols=(1, 2, 3),
    )
)
DEFAULT = (0.45, 0.65, 5, 0.95, 1, 100, 0.98, 1)


def sim(ball=None, mode=0, seed=0, n=8, par=DEFAULT, save=False):
    if np.shape(par) != (8,) or (ball is not None and np.shape(ball) != (4,)) or n < 1:
        raise ValueError("Invalid input")
    out = np.empty((n, 600, 16))
    noise = np.random.default_rng(seed).normal(0, 0.04, (n, 600, 6))
    nodes = np.empty((n, 600, 21, 4)) if save else None
    args = [
        geom,
        None if ball is None else np.array(ball, float),
        noise,
        n,
        mode,
        np.array(par, float),
        out,
        nodes,
    ]
    if lib.run(*(v.ctypes.data if isinstance(v, np.ndarray) else v for v in args)):
        return None
    assert np.isfinite(out).all()
    return (out, nodes) if save else out


free, body = sim(n=1, save=True)


def cases(seed, count):
    rng = np.random.default_rng(seed)
    while count:
        i = rng.integers(100, 501)
        j = rng.integers(10, 21)
        x, y, z, r = body[0, i, j]
        rad = rng.uniform(9, 19)
        d = rng.uniform(-0.85, 0.85) * (r + rad)
        scale = 1 + d / np.hypot(x, y)
        b = np.array([x * scale, y * scale, z, rad])
        if scale <= 0:
            continue
        a = sim(b, n=1)
        if a is None or a[:, :, 0].sum() < 0.01 or a[0, -1, 1] > 0:
            continue
        yield b
        count -= 1


MODES = ["passive", "original", "frozen", "learn", "shift", "memory", "analog"]
HEADER = "site mode lap x y z radius impulse peak rmse_xy mean_radius turns speed_variation peak_tension max_modulation abs_events".split()


def score(a, target=free):
    xy = a[:, :, 3:5]
    err = xy - target[:, :, 3:5]
    # Total variation of tip velocity, excluding two boundary samples.
    variation = np.linalg.norm(np.diff(a[:, :, 3:6], n=2, axis=1), axis=2).sum(1) / 0.01
    angle = np.unwrap(np.arctan2(xy[:, :, 1], xy[:, :, 0]), axis=1)
    return np.stack(
        [
            a[:, :, 0].sum(1),
            a[:, :, 1].max(1),
            np.sqrt((err**2).sum(2).mean(1)),
            np.linalg.norm(xy, axis=2).mean(1),
            (angle[:, -1] - angle[:, 0]) / (2 * np.pi),
            variation,
            a[:, :, 9].max(1),
            abs(a[:, :, 2]).max(1),
            abs(a[:, :, 6]).sum(1),
        ],
        axis=1,
    )


def evaluate(pair):
    i, b = pair
    rows = []
    for name in MODES + ["low", "high", "remove", "clear", "clear_high", "clear_low"]:
        par = list(DEFAULT)
        mode = MODES.index(name) if name in MODES else 3
        if name.endswith("low"):
            par[4] = 0.90
        if name.endswith("high"):
            par[4] = 1.10
        if name == "remove":
            par[5] = 5
        sphere = None if name.startswith("clear") else b
        a = sim(sphere, mode, 73000 + i, par=par)
        if name == "frozen":
            first = a[0]
        if name == "learn":
            np.testing.assert_array_equal(first, a[0])
        for lap, row in enumerate(score(a)):
            rows.append(
                [i, name, lap + 1, *(sphere if sphere is not None else [0] * 4), *row]
            )
    return rows


if __name__ == "__main__":
    with open("trials.csv", "w") as out, ThreadPoolExecutor(max_workers=5) as pool:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        for rows in pool.map(evaluate, enumerate(cases(63017, 128))):
            for row in rows:
                writer.writerow(row[:3] + [f"{v:.9g}" for v in row[3:]])
