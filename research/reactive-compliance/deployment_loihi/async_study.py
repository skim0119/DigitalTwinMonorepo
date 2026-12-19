"""Asynchronous network replay on the numerical SpiRob arm. No motor API."""

import ctypes as ct
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "build/async"
CENTERS = dict(
    clear=None,
    middle=[20.278177529214677, -0.025329973767207282, 155.28796816966084],
    distal=[65.53766968917336, -0.08225837894966745, 218.09788374445273],
)
MODES = ("off", "local", "hold", "buffered", "async", "paced")
GEOM = np.ascontiguousarray(
    np.loadtxt(
        ROOT.parents[2] / "numeric-rigidlink/assets/taper_arm_geometry_joint.csv",
        skiprows=2,
        delimiter=",",
        usecols=(1, 2, 3),
    )
)
assert GEOM.shape == (20, 3)
lib = ct.CDLL(str(OUT / "arm.so"))
ptr = ct.c_void_p
lib.trial_async.argtypes = [ptr, ct.c_int, ct.c_int, ct.c_double] + [ptr] * 6
lib.trial_async.restype = None


def simulate(period, mode, ball=None, delay=None, noise=None, ref=None, amplitude=13.0):
    n = period * 100
    if mode != "off" and ref is None:
        raise ValueError("Need matched free trajectory")
    if mode in ("off", "local"):
        delay = np.zeros(n // 5)
    delay = np.ascontiguousarray(delay, dtype=float)
    if (
        delay.shape != (n // 5,)
        or not np.isfinite(delay).all()
        or not np.all((0 <= delay) & (delay <= 10000))
    ):
        raise ValueError("Invalid delays")
    if noise is None:
        noise = np.zeros((n // 5, 6))
    out = np.empty((n, 16))
    stats = np.empty(5)
    args = [GEOM, ball, delay, noise, ref, out, stats]
    arrays = []
    for a, shape in zip(
        args, [(20, 3), (3,), (n // 5,), (n // 5, 6), (n, 16), (n, 16), (5,)]
    ):
        if a is not None:
            a = np.ascontiguousarray(a, dtype=float)
            if a.shape != shape:
                raise ValueError("Invalid dimensions")
        arrays.append(a)
    data = [None if a is None else a.ctypes.data for a in arrays]
    lib.trial_async(data[0], n, MODES.index(mode), amplitude, *data[1:])
    if not np.isfinite(out).all():
        raise ArithmeticError("Divergence")
    return out, stats


def metrics(a, stats, ref):
    f = a[:, 6]

    def first(mask):
        return int(np.argmax(mask)) if mask.any() else np.nan

    contact = first(f > 0.01)
    payout = first(abs(a[:, 10]) > 0.1)
    return dict(
        peak_N=f.max(),
        force_integral_Ns=f.sum() * 0.01,
        rms_mm=np.sqrt(np.mean(np.sum((a[:, 7:10] - ref[:, 7:10]) ** 2, axis=1))),
        onset_ms=10 * (payout - contact),
        payout_mm=abs(a[:, 10]).max(),
        accepted=int(stats[0]),
        expired=int(stats[1]),
        pending=int(stats[2]),
        held_ms=10 * int(stats[3]),
        uncovered_ms=10 * int(stats[4]),
    )


def trace(filename):
    with open(filename) as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "fixed20Hz"]
    if [int(r["sequence"]) for r in rows] != list(range(600)):
        raise ValueError("Need the complete ordered 20 Hz trace")
    return np.array([float(r["elapsed_from_due_ms"]) for r in rows])


def run(period, case, offset, delays):
    # Prescribed small-radius orbit for the lab pace, original geometry
    # and shortening for the six-second numerical stress test.
    amp = 13.0 if period == 6 else 7.3
    center = CENTERS[case]
    if case == "distal" and period != 6:
        center = [47.0, 0.0, 229.0]
    ref, _ = simulate(period, "off", amplitude=amp)
    noise = np.random.default_rng(29134 + offset).normal(0, 0.04, (period * 20, 6))
    dt = np.resize(np.roll(delays, -offset), period * 20)
    rows = []
    waves = {}
    for label in (*MODES, "async_tail"):
        mode = "async" if label == "async_tail" else label
        latency = dt + (13 if label == "async_tail" else 3)
        a, s = simulate(period, mode, center, latency, noise, ref, amp)
        m = metrics(a, s, ref)
        m["tip_vs_local_mm"] = np.nan
        if "local" in waves:
            m["tip_vs_local_mm"] = np.sqrt(
                np.mean(np.sum((a[:, 7:10] - waves["local"][:, 7:10]) ** 2, axis=1))
            )
        rows.append(dict(period=period, case=case, offset=offset, mode=label, **m))
        waves[label] = a
    return rows, waves


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("delay_csv", type=Path)
    args = parser.parse_args()
    delays = trace(args.delay_csv)
    with open(OUT / "trials.csv", "w") as f:
        writer = None
        for period in (40, 20, 6):
            for case in CENTERS:
                for offset in range(0, len(delays), 25):
                    rows, waves = run(period, case, offset, delays)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=rows[0])
                        writer.writeheader()
                    writer.writerows(rows)
                    if offset == 0:
                        np.savez_compressed(OUT / f"{period}-{case}.npz", **waves)
                f.flush()
                print("Completed", period, case, flush=True)


if __name__ == "__main__":
    main()
