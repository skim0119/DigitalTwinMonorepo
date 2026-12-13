"""Speed and mechanical work in the simulated six-tendon arm."""

import csv
import ctypes as ct
import numpy as np
from field import field
from paths import paths, weights, geom, root, empty
from local_study import save

lib = ct.CDLL(str(root / "build/work_speed.so"))
P, Int = ct.c_void_p, ct.c_int
lib.period.argtypes = [P, P]
lib.period.restype = None
lib.sweep.argtypes = [P, P, Int, P, Int, Int, P, P, P, Int, P]
lib.sweep.restype = Int
lib.sweep_record.argtypes = lib.sweep.argtypes + [P, P, P]
lib.sweep_record.restype = Int
lib.mean_load.argtypes = [ct.c_double, ct.c_double]
lib.mean_load.restype = ct.c_double
with (root / "sg_training.csv").open() as fp:
    best = min(csv.DictReader(fp), key=lambda r: float(r["validation"]))
trained = np.array(
    [float(best[k]) for k in ("gain", "tau", "lateral", "excitation", "threshold")]
)
params = {
    "passive": (0, None),
    "shared": (1, None),
    "local": (2, np.array([6.0, 0.22, 0.1, 0])),
    "six": (3, np.array([6.0, 0.22, 0, 1.1, 0.16])),
    "trained": (4, trained),
}
periods = [
    1.0,
    1.25,
    1.5,
    1.75,
    2,
    2.25,
    2.5,
    2.75,
    3,
    3.25,
    3.5,
    4,
    4.5,
    5,
    5.5,
    6,
    6.5,
    7,
    7.5,
    8,
    9,
    10,
    11,
    12,
]
seeds = range(16)


def command(key, n):
    w = weights(paths[key])
    raw = np.empty((2400, 2))
    lib.period(w.ctypes.data, raw.ctypes.data)
    return resample(raw, n)


def resample(a, n):
    phase = np.arange(1, n + 1) * len(a) / n - 1
    return np.ascontiguousarray(
        np.column_stack(
            [np.interp(phase, np.arange(len(a)), x, period=len(a)) for x in a.T]
        )
    )


def run(xy, balls=empty, mode="passive", reference=None, seed=0, sub=4, record=False):
    n = len(xy)
    code, p = params[mode]
    xy = np.ascontiguousarray(xy, float)
    balls = np.ascontiguousarray(balls, float)
    if (
        geom.shape != (20, 3)
        or xy.shape != (n, 2)
        or (len(balls) and balls.shape[1:] != (4,))
        or n < 12
        or sub < 1
    ):
        raise ValueError("geometry")
    if code and (
        reference is None
        or reference.shape != (2 * n, 24)
        or not reference.flags.c_contiguous
        or reference.dtype != float
    ):
        raise ValueError("reference")
    data = np.zeros((2 * n, 24))
    noise = np.random.default_rng(39134 + seed).normal(0, 0.04, (2 * n, 6))
    if record:
        poses = np.zeros((2 * n + 1, 21, 4))
        loads = np.zeros((2 * n, len(balls)))
        spikes = np.zeros((2 * n, 6))
    status = lib.sweep_record(
        geom.ctypes.data,
        xy.ctypes.data,
        n,
        balls.ctypes.data,
        len(balls),
        code,
        None if p is None else p.ctypes.data,
        None if not code else reference.ctypes.data,
        noise.ctypes.data,
        sub,
        data.ctypes.data,
        poses.ctypes.data if record else None,
        loads.ctypes.data if record else None,
        spikes.ctypes.data if record else None,
    )
    if status or not np.isfinite(data).all():
        raise ArithmeticError(status)
    return (data, poses, loads, spikes) if record else data


def metrics(d, target):
    n = len(target)
    tip = d[:, 6:9].reshape(2, n, 3)
    err = np.linalg.norm(tip - target, axis=2)
    # Twelve non-overlapping time windows. Visit each reference midpoint in order.
    gate = max(
        np.linalg.norm(tip[:, b] - target[b[len(b) // 2]], axis=2).min(1).max()
        for b in np.array_split(np.arange(n), 12)
    )
    return dict(
        peak_N=d[:, 9].max(),
        impulse_Ns=d[:, 10].sum() / 2,
        positive_mJ=d[:, 11].sum() / 2,
        negative_abs_mJ=d[:, 12].sum() / 2,
        net_mJ=(d[:, 11] - d[:, 12]).sum() / 2,
        positive_mW=d[:, 11].sum() / (0.02 * n),
        travel_mm=d[:, 13].sum() / 2,
        rate_mm_s=d[:, 14].max(),
        tension_N=d[:, 15].max(),
        rms_mm=np.sqrt((err**2).mean(1)).max(),
        end_mm=err[:, -1].max(),
        gate_mm=gate,
        end_N=d[n - 1 :: n, 9].max(),
        cycle1_mJ=d[:n, 11].sum(),
        cycle2_mJ=d[n:, 11].sum(),
    )


def batch(pair, sub=4):
    key, sec = pair
    n = round(sec * 100)
    xy = command(key, n)
    free = run(xy, sub=sub)
    target = resample(run(command(key, 600), sub=sub)[600:, 6:9], n)

    def record(scene, mode, seed, d):
        return dict(
            path=key,
            layout=scene,
            seconds=sec,
            controller=mode,
            seed=seed,
            **metrics(d, target),
        )

    rows = [record("clear", "passive", -1, free)]
    for layout, balls in [("pair", field[:2]), ("six", field)]:
        rows.append(record(layout, "passive", -1, run(xy, balls, sub=sub)))
        for seed in seeds:
            for mode in list(params)[1:]:
                d = run(xy, balls, mode, free, seed, sub=sub)
                rows.append(record(layout, mode, seed, d))
    return rows


if __name__ == "__main__":
    from multiprocessing import get_context

    with get_context("spawn").Pool(4) as pool:
        parts = pool.map(batch, [(k, t) for k in paths for t in periods], chunksize=1)
    save("work_trials.csv", sum(parts, []))
