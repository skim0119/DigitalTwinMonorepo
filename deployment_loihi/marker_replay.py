"""Software LIF and optional chip replay of measured loads. Never sends motor commands."""

import json
import time
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from contextlib import ExitStack

HERE = Path(__file__).parent
folder = HERE / "build/marker"
PHASE = np.linspace(0, 2 * np.pi, 181)
G = 9.80665
# One recorded sample per 50 ms bin, causal last sample. Reflex clock here is 20 Hz.
DT = 0.05


def read(path):
    if path.suffix == ".npz":
        with np.load(path) as data:
            return data["phase"], data["loads_N"], data["cmd_N"], data["world_gain"]
    with path.open() as f:
        rows = [json.loads(line) for line in f]
    a = [r for r in rows if r["kind"] == "sample" and r["acquired"]]
    if rows[-1]["kind"] != "complete" or not a or not any(r["laps"] for r in a):
        raise ValueError(f"Incomplete {path.name}")
    a = a[: next(i + 1 for i, r in enumerate(a) if r["laps"])]
    t = np.array([r["t"] for r in a])
    xyz = np.array([r["world_xyz_mm"] for r in a])
    angle = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
    grid = np.arange(t[0], t[-1], DT)
    idx = t.searchsorted(grid, side="right") - 1
    if np.any(np.diff(idx) <= 0):
        raise ValueError("Sample gap")
    phases = np.array([r["phase"] for r in a])[idx]
    loads = G * np.array([r["load"] for r in a])[idx]
    cmds = G * np.array([r["command"] for r in a])[idx]
    print(
        path.name,
        "seconds, turns, radial RMS mm, peak kgf",
        np.round(
            [
                t[-1] - t[0],
                (angle[-1] - angle[0]) / (2 * np.pi),
                np.mean((np.linalg.norm(xyz[:, :2], axis=1) - 35) ** 2) ** 0.5,
                loads.max() / G,
            ],
            4,
        ),
    )
    q = np.array([r["base_xyzw"] for r in a])[idx]
    gain = np.load(folder / "progress-base-gain.npy")
    world_gain = Rotation.from_quat(q).as_matrix() @ gain
    return phases, loads, cmds, world_gain


def replay(error, deadband, send=None):
    v = np.zeros(6)
    last = np.full(6, -100)
    spikes = np.zeros(error.shape, bool)
    drive = np.zeros_like(error)
    for i, e in enumerate(error):
        x = np.maximum(abs(e) - deadband, 0) * (i - last >= 5)
        drive[i] = np.clip(np.rint(12800 * x), 0, 4095)
        if send is None:
            v = 0.6 * v + x
            fired = v >= 0.16
        else:
            fired = send(drive[i]).astype(bool)
        last[fired] = i
        v[fired] = 0
        spikes[i] = fired
    return spikes, drive


def direction(phase, error, spikes, gain, band):
    # Physical directions from calibrated horizontal pull responses.
    axes = np.swapaxes(gain[..., :2, :], -1, -2).copy()
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
    basis = np.linalg.pinv(
        np.concatenate([axes, np.ones_like(axes[..., :1])], axis=-1)
    )[..., :2, :]
    z = np.einsum("...ij,...j->...i", basis, error)
    r, b = [
        np.sum(z * np.stack([np.cos(phase + h), np.sin(phase + h)], 1), axis=1)
        for h in [0, 0.6]
    ]
    proj = np.where(r * b < 0, r, b)
    ve = np.zeros((2, 12))
    vi = np.zeros((2, 4))
    adapt = np.zeros_like(ve)
    exc = np.zeros(2)
    inh = np.zeros(2)
    fac = supp = target = mid = y = 0.0
    out = []
    for i, r in enumerate(proj):
        trigger = spikes[i].any() and spikes[max(0, i - 2) : i + 1].any(0).sum() >= 2
        fac = 1.0 if trigger else fac * 0.8
        supp *= 0.95
        drive = np.sign(r) * max(abs(r) - band, 0) * (1 + 3 * fac * (1 - supp))
        ve = np.maximum(
            0,
            0.85 * ve
            + np.maximum([drive, -drive], 0)[:, None]
            + (0.18 * exc - 0.55 * inh[::-1])[:, None]
            - adapt,
        )
        vi = 0.85 * vi + 1.5 * exc[:, None]
        E = ve >= 0.65 + 0.06 * np.arange(12)
        inhibitory = vi >= 0.35 + 0.15 * np.arange(4)
        ve[E] = 0
        vi[inhibitory] = 0
        adapt = 0.93 * adapt + 0.075 * E
        exc = E.mean(1)
        inh = inhibitory.mean(1)
        if E.any():
            supp = 1.0
        target = np.clip(np.exp(-DT / 0.38) * target + 1.8 * (exc[0] - exc[1]), -12, 12)
        for _ in range(round(DT / 0.0025)):
            mid += (1 - np.exp(-0.05)) * (target - mid)
            y += np.clip((1 - np.exp(-0.05)) * (mid - y), -0.15, 0.15)
        out.append([trigger, E.sum(), inhibitory.sum(), y])
    return np.array(out)


def adjusted(run):
    _, load, cmd, _ = run
    pred = load.copy()
    for i in range(1, len(load)):
        pred[i] = pred[i - 1] + (1 - np.exp(-DT / 0.3)) * (cmd[i - 1] - pred[i - 1])
    return load - pred


def hardware(errors):
    from quant import NET, SIGN, connect, clock_offset

    offset = clock_offset()
    with ExitStack() as stack:
        b = connect()
        stack.callback(b.close)
        old = b.status()
        if (
            old["backend"] != "loihi1"
            or old["state"] not in ("loaded", "stopped")
            or old["network_tick"] != 0
            or old["fault"]
            or old["logging"]
        ):
            raise RuntimeError("Need idle loaded Loihi 1")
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
        recording = b.start_logging(level=3)
        stack.callback(b.stop_logging)
        b.start()
        stack.callback(b.stop)
        times = []

        def send(x):
            k = len(times)
            start = time.monotonic()
            r = b.step(
                (SIGN * x / 2048).tolist(),
                sequence=k,
                timestamp_us=int((time.time() + offset) * 1e6),
                timeout_ms=500,
            )
            times.append((time.monotonic() - start) * 1000)
            sp = SIGN * r.output
            if (
                r.source_sequence != k
                or r.network_tick != k + 1
                or not np.isin(sp, [0, 1]).all()
            ):
                raise RuntimeError("Unexpected board reply")
            return sp

        results = []
        for e in errors:
            if results:
                for _ in range(24):
                    send(np.zeros(6))
            results.append(replay(e, 0.45, send)[0])
        print(
            "timing",
            np.percentile(times, [50, 99, 100]),
            "over 50 ms",
            sum(t > 50 for t in times),
            "counts",
            b.status()["counts"],
            recording,
        )
        return results, times


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:] if p != "--chip"]
    runs = list(map(read, paths))
    errors = list(map(adjusted, runs))
    soft = []
    for run, e in zip(runs, errors):
        s, d = replay(e, 0.45)
        p = direction(run[0], e, s, run[3], 0.35)
        print(
            "software", len(s), s.sum(), p[:, :3].sum(0), abs(p[:, 3]).max(), flush=True
        )
        soft.append(s)
    if "--chip" in sys.argv:
        folder.mkdir(parents=True, exist_ok=True)
        board, times = hardware(errors)
        for path, run, e, s, h in zip(paths, runs, errors, soft, board):
            p = direction(run[0], e, h, run[3], 0.35)
            print(
                "board",
                path.name,
                len(s),
                h.sum(),
                p[:, :3].sum(0),
                abs(p[:, 3]).max(),
                "mismatches",
                (s != h).sum(),
            )
            np.savez_compressed(
                folder / (path.stem + ".npz"),
                world_gain=run[3],
                phase=run[0],
                loads_N=run[1],
                cmd_N=run[2],
                errors_N=e,
                software=s,
                chip=h,
                events=p,
                session_ms=times,
            )
