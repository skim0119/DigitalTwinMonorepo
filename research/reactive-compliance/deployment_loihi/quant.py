"""Paired, simulation-clock Loihi 1 sensory substitution. See QUANT.md."""

import ctypes as ct
import json
import subprocess
import sys
import time
from contextlib import ExitStack
import numpy as np
from arm_client import plant, CENTERS, N, connect, directory

SIGN = np.array([1, -1, 1, -1, 1, -1])
NET = dict(
    inputs=6,
    weights=np.eye(6).tolist(),
    threshold=32,
    voltage_decay=1638,
    current_decay=4095,
    refractory=1,
    recurrent=1,
    inhibition=1,
)


def clock_offset():
    samples = []
    with subprocess.Popen(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "loihi",
            'python3 -u -c "import sys,time; [print(time.time()) for line in sys.stdin]"',
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as p:
        for i in range(12):
            a = time.time()
            print("time", file=p.stdin, flush=True)
            v = float(p.stdout.readline())
            z = time.time()
            if i:
                samples.append((z - a, v - (a + z) / 2))
        p.stdin.close()
    rtt, offset = min(samples)
    if rtt > 0.05:
        raise RuntimeError("Clock uncertainty")
    return offset


def trial(free, case, seed, mode, send=None):
    noise = np.random.default_rng(29134 + seed).normal(0, 0.04, (N, 6))
    data = np.empty_like(free)
    spikes = np.zeros((N, 6))
    errors = np.zeros_like(spikes)
    drives = np.zeros_like(spikes)
    v = np.zeros(6)
    ready = np.zeros(6)
    with plant() as arm:
        inject = arm.lib.inject
        inject.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
        inject.restype = None
        for i, e in enumerate(errors):
            if i >= 2:
                e[:] = data[i - 2, :6] - free[i - 2, :6] + noise[i - 2]
            x = np.maximum(abs(e) - 0.09, 0) * (i >= ready)
            drives[i] = np.clip(np.rint(x * 12800), 0, 4095)
            if mode == "chip":
                spikes[i] = send(drives[i])
            elif mode == "integer":
                v = v * 2458 // 4096 + drives[i]
                spikes[i] = v > 2048
            else:
                v = 0.6 * v + x
                spikes[i] = v >= 0.16
            fired = spikes[i].astype(bool)
            ready[fired] = i + 5
            v[fired] = 0
            if mode != "original":
                inject(arm.p, i, e.ctypes.data, spikes[i].ctypes.data)
            data[i] = arm.step(i, 23 if mode == "original" else 0, e, CENTERS[case])
    return data, spikes, errors, drives


def compare(ref, run):
    a, s = ref[:2]
    b, t = run[:2]
    diff = b - a
    return dict(
        peak_N=b[:, 6].max(),
        delta_peak_N=b[:, 6].max() - a[:, 6].max(),
        max_force_delta_N=abs(diff[:, 6]).max(),
        max_tip_delta_mm=np.linalg.norm(diff[:, 7:10], axis=1).max(),
        max_payout_delta_mm=abs(diff[:, 16]).max(),
        spikes=int(t.sum()),
        changed_bits=int((s != t).sum()),
    )


def main():
    with plant() as arm:
        free = np.array([arm.step(i, 0, arm.zero, None) for i in range(N)])
    cases = [("middle", 0), ("distal", 0), ("clear", 0)]
    if "--scan" in sys.argv:
        cases = [(c, i) for i in range(200) for c in ("middle", "distal")]
    if "--challenge" in sys.argv:
        cases = [("middle", 42), ("distal", 93), ("middle", 157)]
    pairs = {}
    for case, seed in cases:
        ref = trial(free, case, seed, "float")
        q = trial(free, case, seed, "integer")
        if "--scan" not in sys.argv or seed == 0:
            np.testing.assert_array_equal(
                ref[0], trial(free, case, seed, "original")[0]
            )
        pairs[case, seed] = ref, q
        if seed == 0 or np.any(ref[1] != q[1]):
            print(case, seed, compare(ref, q))
    if "--scan" in sys.argv:
        rows = [compare(a, b) for a, b in pairs.values()]
        print(
            len(rows),
            "pairs,",
            sum(r["changed_bits"] > 0 for r in rows),
            "spike differences,",
            sum(r["max_tip_delta_mm"] > 0 for r in rows),
            "trajectory differences",
        )
        return
    if "--chip" not in sys.argv:
        return
    folder = directory()
    offset = clock_offset()
    stats = dict(network=NET, offset_s=offset, cases={})
    with ExitStack() as stack:
        b = connect()
        stack.callback(b.close)
        old = b.status()
        if (
            old["state"] not in ("loaded", "stopped")
            or old["backend"] != "loihi1"
            or old["logging"]
        ):
            raise RuntimeError("Need idle Loihi 1")
        cfg = old["config"]
        if cfg["ticks"] != 1 or cfg["mode"] != "external":
            raise RuntimeError("Need one external tick")
        b.load_network("recurrent_lif", **NET)
        stack.callback(b.load_network, **old["network"])
        b.configure(alpha=1.0, gain=2048.0, max_age_ms=450)
        stack.callback(
            b.configure, **{k: cfg[k] for k in ("alpha", "gain", "max_age_ms")}
        )
        b.initialize()
        stats["recording"] = b.start_logging(level=3)
        stack.callback(b.stop_logging)
        b.start()
        stack.callback(b.stop)
        times = []

        def send(d):
            k = len(times)
            start = time.monotonic()
            r = b.step(
                (SIGN * d / 2048).tolist(),
                sequence=k,
                timestamp_us=int((time.time() + offset) * 1e6),
                timeout_ms=500,
            )
            times.append(1000 * (time.monotonic() - start))
            sp = SIGN * r.output
            if (
                r.source_sequence != k
                or r.network_tick != k + 1
                or not np.isin(sp, [0, 1]).all()
            ):
                raise RuntimeError(r)
            return sp

        for (case, seed), (ref, q) in pairs.items():
            if times:
                for _ in range(24):
                    send(np.zeros(6))
            chip = trial(free, case, seed, "chip", send)
            key = f"{case}_{seed}"
            row = dict(
                float_peak_N=ref[0][:, 6].max(),
                float_spikes=int(ref[1].sum()),
                integer_vs_float=compare(ref, q),
                chip_vs_float=compare(ref, chip),
                chip_vs_integer=compare(q, chip),
            )
            stats["cases"][key] = row
            print(key, row)
            np.savez(
                folder / (key + ".npz"),
                data=chip[0],
                spikes=chip[1],
                errors=chip[2],
                drives=chip[3],
                reference=ref[0],
                reference_spikes=ref[1],
            )
        stats.update(
            counts=b.status()["counts"],
            steps=len(times),
            median_ms=np.median(times),
            max_ms=max(times),
        )
    (folder / "report.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["counts"])


if __name__ == "__main__":
    main()
