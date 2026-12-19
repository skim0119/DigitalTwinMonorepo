"""Two stationary spheres, autonomous, simulated LIF movement and feedback."""

import csv
import ctypes as ct
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent
geom = np.ascontiguousarray(
    np.loadtxt(
        root.parents[2] / "numeric-rigidlink/assets/taper_arm_geometry_joint.csv",
        delimiter=",",
        skiprows=2,
        usecols=(1, 2, 3),
    )
)
run = ct.CDLL(str(root / "build/paths.so")).path_trial_train
run.argtypes = (
    [ct.c_void_p] * 3
    + [ct.c_int]
    + [ct.c_void_p] * 8
    + [ct.c_int, ct.c_void_p, ct.c_void_p]
)
run.restype = ct.c_int


def weights(path):
    if np.shape(path) != (120, 2) or not np.isfinite(path).all():
        raise ValueError("Expected 120 finite XY commands")
    # Undo the four 400 Hz low-pass poles for each retained harmonic.
    spectrum = np.fft.rfft(path, axis=0)
    omega = 2 * np.pi * np.arange(61) / 2400
    spectrum[7:] = 0
    return np.ascontiguousarray(
        np.fft.irfft(
            spectrum * (20 * (64 - 63 * np.exp(-1j * omega)) ** 4)[:, None], axis=0
        )
    )


def trial(
    w,
    balls,
    base=None,
    seed=0,
    *,
    full=False,
    local=None,
    record=False,
    training=None,
    probe=None,
    direct=False,
    extended=False,
):
    balls = np.ascontiguousarray(balls, dtype=float)
    w = np.ascontiguousarray(w, dtype=float)
    if (
        geom.shape != (20, 3)
        or w.shape != (120, 2)
        or balls.ndim != 2
        or balls.shape[1] not in (3, 4)
        or not np.isfinite(balls).all()
    ):
        raise ValueError("Invalid geometry or weights")
    if balls.shape[1] == 3:
        balls = np.column_stack((balls, np.full(len(balls), 14.0)))
    if np.any(balls[:, 3] <= 0):
        raise ValueError("Nonpositive radius")
    loads = np.zeros((2400, len(balls)))
    if base is not None:
        base = np.ascontiguousarray(base, dtype=float)
        if base.shape != (600, 19):
            raise ValueError("Invalid reference")
    noise = np.random.default_rng(29134 + seed).normal(0, 0.04, (600, 6))
    rows = np.zeros((600, 19))
    nodes = np.empty((600, 21, 4))
    events = np.empty((2400, 120), np.uint8)
    trace = np.zeros((600, 24))
    if local is not None:
        local = np.ascontiguousarray(local, dtype=float)
        if (
            local.shape != (4,)
            or base is None
            or not np.isfinite(local).all()
            or local[1] <= 0
        ):
            raise ValueError(
                "Expected gain, decay, lateral weight and unsigned flag with a reference"
            )
    commands = np.empty((600, 6))
    anchor = (
        np.zeros((600, 18))
        if probe is None
        else np.ascontiguousarray(probe, dtype=float)
    )
    mode = 0
    if training is not None:
        if local is not None or base is None or anchor.shape != (600, 18):
            raise ValueError("Invalid training inputs")
        local = np.ascontiguousarray(training, dtype=float)
        if (
            local.shape != (5,)
            or not np.isfinite(local).all()
            or min(local[1], local[4]) <= 0
        ):
            raise ValueError("Invalid model")
        mode = 3 if direct else 2 if probe is not None else 1
    code = run(
        geom.ctypes.data,
        w.ctypes.data,
        balls.ctypes.data,
        len(balls),
        None if base is None else base.ctypes.data,
        noise.ctypes.data,
        rows.ctypes.data,
        nodes.ctypes.data,
        events.ctypes.data,
        loads.ctypes.data,
        None if local is None else local.ctypes.data,
        trace.ctypes.data,
        mode,
        anchor.ctypes.data,
        commands.ctypes.data,
    )
    if code or not np.isfinite(rows).all():
        raise ValueError(code)
    if extended:
        return rows, nodes, events, loads, trace, anchor, commands
    if record:
        return rows, nodes, events, loads, trace
    return (rows, nodes, events, loads) if full else (rows, nodes, events)


t = np.arange(120) * np.pi / 60
paths = {
    "eight": np.c_[-0.92 * np.cos(t), 0.54 * np.sin(2 * t)],
    "loop": np.c_[
        -0.85 * np.cos(t) + 0.18 * np.sin(2 * t),
        -0.76 * np.sin(t) + 0.16 * np.cos(3 * t),
    ],
}

balls = np.array([[-50.0, -40, 220], [55.0, 40, 220]])
empty = np.empty((0, 3))


def study(key, path):
    w = weights(path)
    a, b, e = trial(w, empty)
    passive, off, _ = trial(w, balls)
    reversed_loads = trial(w, balls[::-1])[0]
    np.testing.assert_allclose(passive[:, 6:8], reversed_loads[:, 7:5:-1], atol=1e-8)

    def metrics(mode, seed, r, n):
        delta = np.linalg.norm(n[:, -1, :3] - b[:, -1, :3], axis=1)
        return dict(
            path=key,
            mode=mode,
            seed=seed,
            peak_A_N=r[:, 6].max(),
            peak_B_N=r[:, 7].max(),
            impulse_Ns=r[:, 15:17].sum(),
            contact_s=r[:, 18].sum(),
            end_mm=delta[-1],
            max_mm=delta.max(),
            peak_payout_mm=abs(r[:, 8]).max(),
            final_load_N=r[-1, 17],
        )

    yield metrics("off", -1, passive, off)
    for seed in range(32):
        active, on, events = trial(w, balls, a, seed)
        np.testing.assert_array_equal(e, events)
        yield metrics("on", seed, active, on)
        clear, cn, _ = trial(w, empty, a, seed)
        yield metrics("clear_on", seed, clear, cn)
        if seed == 0:
            rows = np.stack([a, passive, active])
            np.savez_compressed(
                root / "build" / f"{key}.npz",
                shapes=np.stack([b, off, on]),
                center=balls,
                reference=b[:, -1, :3],
                force=rows[:, :, 17],
                loads=rows[:, :, 6:8],
                payout=rows[:, :, 8],
                spikes=rows[1:, :, 9:15],
                movement=e,
            )


if __name__ == "__main__":
    results = [row for key, path in paths.items() for row in study(key, path)]
    with (root / "path_results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for key in paths:
        for mode in ["off", "on", "clear_on"]:
            subset = [r for r in results if r["path"] == key and r["mode"] == mode]
            print(key, mode)
            for col in list(subset[0])[3:]:
                print(
                    col,
                    np.round(np.percentile([r[col] for r in subset], [0, 50, 100]), 5),
                )
