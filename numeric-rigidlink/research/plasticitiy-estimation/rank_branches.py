"""Select counterbends with joint plastic and Maxwell estimates, no test labels."""

import argparse
import hashlib
from pathlib import Path
import time

import numpy as np

from rank_transfer import (
    ACTIONS,
    HZ,
    LAPS,
    LEAD,
    PATHS,
    TASKS,
    paths,
    preparation,
    q,
    rank,
    restored,
    source,
    t,
)


def choose(src, out, shard):
    start = time.time()
    hz = 240
    # Reuse only the measured history. Do not open outcomes or true states.
    with np.load(out / f"rank{shard}-{hz}.npz") as data:
        y = data["sensed"]
    d = source(src)
    wp = q.fit(d["clean"], d["rest"])
    wz = q.fit(d["clean"], d["z0"])
    fingerprint = hashlib.sha256(wp.tobytes() + wz.tobytes()).hexdigest()
    n = len(y)
    p = q.infer(y, wp)
    z = (np.c_[q.features(y), np.ones(n)] @ wz).reshape(n, 2, 19, 3)
    hyp = restored(p, z, hz)
    ready, params, spacing = preparation(hyp, np.ones((n, 5)), hz)
    demands, _ = paths()
    count = len(params)
    print(fingerprint, "prepared", time.time() - start, spacing.min())
    records = []
    for i in PATHS:
        ans = q.task(
            ready,
            params,
            np.ones(count),
            np.zeros((count, (LEAD + LAPS) * HZ, 6)),
            hz,
            servo=t.servo(count),
            targets=np.broadcast_to(demands[i], (count, *demands[i].shape)),
        )
        axis = np.degrees(ans["axis"][:, ::25, :2]).reshape(n, len(ACTIONS), 32, 2)
        score = rank(axis)
        records.append(
            dict(
                axis=axis,
                cost=score,
                choice=score.argmin(-1),
                approach=ans["approach"].min(),
                peak=ans["peak"].max(),
            )
        )
        print(TASKS[i][0], time.time() - start)
    q.save(
        out / f"branch{shard}-{hz}.npz",
        **{k: np.stack([r[k] for r in records]) for k in records[0]},
        hz=hz,
        digest=fingerprint,
        targets=[TASKS[i][0] for i in PATHS],
        actions=ACTIONS,
        sensed=y,
        spacing=spacing,
        est=p,
        zest=z,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("shard", type=int, choices=[0, 1])
    args = ap.parse_args()
    choose(args.src, args.out, args.shard)
