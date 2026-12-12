"""Offline experiments with six nonnegative simulated tendon inputs. No device I/O."""

import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import jax
import jax.numpy as j
import simulate as s
import kernel as k


def pulse(state, c, force, duration, release, ramp=1.0):
    def step(i, carry):
        x, travel, peak = carry
        t = (i + 1) * s.DT
        u = j.clip(j.minimum(t, duration - t) / ramp, 0, 1) * force
        nxt, dp = k.advance(x, u, s.DT, c)
        return (
            nxt,
            travel + j.linalg.norm(dp, axis=1),
            j.maximum(peak, j.linalg.norm(x[2][:, :2], axis=1)),
        )

    return jax.lax.fori_loop(
        0, (duration + release) * s.HZ, step, (state, j.zeros(19), j.zeros(19))
    )


def sweep(path):
    forces = np.concatenate(
        [np.eye(6) * a for a in [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]]
    )

    @jax.jit
    @jax.vmap
    def trial(u):
        state = s.blank()
        rows = []
        for t in [6, 14, 20]:
            state, travel, peak = pulse(state, s.C, u, t, 0, ramp=1.0)
            rows.append((k.log(state[1]), travel, peak))
        state, _, _ = pulse(state, s.C, u * 0, 0, 40)
        return rows, k.log(state[0])

    rows, q = jax.device_get(trial(forces))
    out = dict(forces=forces, q=q)
    for i, (p, d, peak) in enumerate(rows):
        print(
            "pulse",
            i,
            "per-joint rms by amplitude and channel",
            np.sqrt((np.degrees(p) ** 2).sum(-1).mean(-1)).reshape(-1, 6).round(3),
        )
        print(
            "Peak set by joint", np.degrees(np.linalg.norm(p, axis=-1)).max(0).round(3)
        )
        out.update({f"p{i}": p, f"d{i}": d, f"peak{i}": peak})
    np.savez(path / "sweep.npz", **out)


if __name__ == "__main__":
    start = perf_counter()
    sweep(Path(sys.argv[1]))
    print("elapsed", perf_counter() - start)
