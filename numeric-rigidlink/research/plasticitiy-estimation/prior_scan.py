"""Replay the original 780 + 60 + 40 s scan from the same unseen histories."""

import argparse
from pathlib import Path
import time
import numpy as np
import jax
import jax.numpy as j
import quick_scan as q
from quick_scan import m, k, HZ, SIGMA, LEAD, LAPS


def run(out, hz):
    start = time.time()
    n = m.N
    x, z = q.histories(q.TEST, n, hz, read=0)
    side = np.tile([1.0, -1.0], n)
    rng = np.random.default_rng(q.TEST + 2000)
    rng.normal(size=(n, q.READ * HZ, 3, 6))
    rng.normal(size=(2 * n, q.MID * HZ, 3, 6))
    common = rng.normal(size=(2 * n, (LEAD + LAPS) * HZ, 6))
    extra = rng.normal(size=(2 * n, (m.ACQUIRE - LEAD) * HZ, 6))
    noise = np.concatenate([extra, common], axis=1) * SIGMA
    plans = m.inputs()[-1][0, 2:]

    @jax.jit
    @jax.vmap
    def prepare(st, f, commands):
        return m.prepare(f, commands, True, hz, initial=st)

    @jax.jit
    @jax.vmap
    def scan(st, f, side, noise):
        r = m.scan(st, f, side, noise, 0.0, 0.0, hz)
        a = k.rotate(r["rot"][-q.OUT * LAPS :], j.array([0.0, 0.0, -1.0]))
        return dict(
            pos=r["tip"][-q.OUT * LAPS :],
            axis=a,
            approach=r["ratio"].min(),
            travel=r["travel"][-HZ * LAPS :].sum(),
        )

    f = np.repeat(z["f"], 2, axis=0)
    st, ratio = prepare(jax.tree.map(lambda x: j.repeat(x, 2, axis=0), x), f, plans)
    print("prior prepared", np.asarray(ratio).min(), time.time() - start)
    result = jax.tree.map(np.asarray, scan(st, f, side, noise))
    stats = q.metrics(result, side)
    print("prior", stats["ok"].sum(), np.median(stats["tilt"]), time.time() - start)
    q.save(
        out / f"prior{hz}.npz",
        **z,
        side=side,
        screen=np.asarray(ratio),
        **result,
        **stats,
        elapsed=np.full(2 * n, 840),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--hz", type=int, default=240)
    args = ap.parse_args()
    run(args.out, args.hz)
