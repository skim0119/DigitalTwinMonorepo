"""Recheck with twice the rate, independent 26 N training and frozen flow."""

from pathlib import Path
import argparse
import hashlib
import time

import numpy as np
import jax
import jax.numpy as j

import reversal_transfer as r
from reversal_transfer import q, t, tw


def run(folder, out, shard, n=96):
    start = time.time()
    d = r.source(folder)
    # The fits never share response labels. No target score is available.
    weights = []
    hashes = []
    for i in (0, 4):
        w = r.fit(d, *r.training(d, command=i))
        weights.append(w)
        hashes.append(
            hashlib.sha256(b"".join(a.tobytes() for a in w.values())).hexdigest()
        )
        print("source", r.LABELS[i], hashes[-1], time.time() - start)
    for name in ("rest", "z0", "lift"):
        np.testing.assert_array_equal(weights[0][name], weights[1][name])
    hz = 480
    x, v = tw.twin_inputs(n, r.SEED + shard, hz, bool(shard))
    p, z, _, res = r.infer(weights[0], v["sensed"])
    res2 = r.infer(weights[1], v["sensed"])[-1]
    # True arm, estimated nominal arm, same estimate with new plastic flow
    # suppressed at the start of the reversal, and nominal blank baseline.
    size = 2 * n
    model = r.restored(p, z, hz)
    batch = jax.tree.map(
        lambda a, b, c: j.concatenate([a, b, b, c[None]]), x, model, t.s.blank()
    )
    f = np.vstack([v["f"], np.ones((2 * size + 1, 5))])
    rate = np.r_[np.ones(2 * size), np.zeros(size), 1.0]
    cmds = r.inputs()
    raw = []
    flow = []
    screen = []
    for i in (0, 3):
        states = jax.tree.map(lambda a: j.concatenate([a] * 3), batch)
        ans, dp, sep = r.integrate(
            states,
            np.tile(f, (3, 1)),
            np.repeat(cmds[i : i + 3], len(f), axis=0),
            hz,
            np.tile(rate, 3),
        )
        raw.extend(np.split(ans, 3))
        flow.extend(np.split(dp, 3))
        screen.extend(np.split(sep, 3))
        print("check", i, time.time() - start)
    raw = np.asarray(raw)
    actual = raw[:, :size]
    base = raw[:, -1:]
    estimates = [
        r.compose(h[m][None], base, m == "direct_world")
        for h in (res, res2)
        for m in ("direct_body", "direct_world")
    ]
    estimates.extend([raw[:, size : 2 * size], raw[:, 2 * size : 3 * size]])
    names = ["body12", "world12", "body26", "world26", "plastic_z", "fixed_reference"]
    error = np.stack(
        [
            np.degrees(2 * np.arccos(np.clip(np.abs((actual * b).sum(-1)), 0, 1)))
            for b in estimates
        ]
    )
    for m, e in zip(names, error):
        print(
            m,
            "loading",
            np.sqrt(np.mean(e[:, :, : r.MOTION] ** 2, axis=(1, 2))).round(3),
            "released",
            np.sqrt(np.mean(e[:, :, -1] ** 2, axis=1)).round(3),
        )
    q.save(
        out / f"check{shard}.npz",
        hz=hz,
        seed=r.SEED + shard,
        modes=names,
        targets=r.LABELS,
        digest=hashes,
        errors=error.astype(np.float32),
        flow=np.array(flow),
        spacing=np.array(screen),
        f=v["f"],
        spec=v["spec"],
        sign=v["sign"],
    )
    print("elapsed", time.time() - start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("shard", type=int, choices=[0, 1])
    args = ap.parse_args()
    run(args.src, args.out, args.shard)
