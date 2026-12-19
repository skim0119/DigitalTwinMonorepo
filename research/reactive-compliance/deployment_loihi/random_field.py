"""Paired held-layout study. Never condition layout sampling on controller outcomes."""

import sys
import numpy as np
from functools import lru_cache
from work_speed import (
    command,
    run,
    metrics,
    resample,
    paths,
    params,
    periods,
    root,
    save,
)
from multiprocessing import get_context

N = 36
models = list(params)
cache = root / "build" / "random"


@lru_cache(None)
def setup(key, t):
    xy = command(key, round(t * 100))
    ref = run(xy)
    target = resample(run(command(key, 600))[600:, 6:9], len(xy))
    return xy, ref, target


def generate(grazing=False):
    rng = np.random.default_rng(20261213 + int(grazing))
    if grazing:
        # Bound intrusion against the union of both free arm trajectories.
        free = np.concatenate(
            [run(command(key, 600), record=True)[1][601::4] for key in paths]
        )
        base = free[:, :-1, :3].reshape(-1, 3)
        delta = free[:, 1:, :3].reshape(-1, 3) - base
        rr = np.maximum(free[:, :-1, 3], free[:, 1:, 3]).ravel()
        d2 = (delta**2).sum(1)

        def intrusion(pos):
            offset = pos - base
            frac = np.clip((offset * delta).sum(1) / d2, 0, 1)
            return (rr - np.linalg.norm(offset - frac[:, None] * delta, axis=1)).max()

    starts = np.stack(
        [
            run(command(key, round(t * 100)), record=True)[1][0]
            for key in paths
            for t in periods
        ]
    )
    a, b = starts[:, :-1, :3], starts[:, 1:, :3]
    v = b - a
    lengths = (v * v).sum(-1)
    radii = np.maximum(starts[:, :-1, 3], starts[:, 1:, 3])
    layouts = []
    for count in rng.permutation(np.tile(np.arange(1, 13), 1 if grazing else N // 12)):
        balls = []
        for _ in range(10000):
            z = rng.uniform(130, 245)
            radius = rng.uniform(7, 18)
            az = rng.uniform(0, 2 * np.pi)
            reach = np.interp(z, [130, 165, 200, 225, 245], [15, 25, 43, 71, 86])
            rho = np.sqrt(rng.uniform(14**2, (reach + (30 if grazing else 12)) ** 2))
            pos = np.array([rho * np.cos(az), rho * np.sin(az), z])
            if any(
                np.linalg.norm(pos - other[:3]) < radius + other[3] + 2
                for other in balls
            ):
                continue
            f = np.clip(((pos - a) * v).sum(-1) / lengths, 0, 1)
            if np.any(
                np.linalg.norm(a + f[:, :, None] * v - pos, axis=2) < radii + radius + 1
            ):
                continue
            if grazing and not 1 <= radius + intrusion(pos) <= 6:
                continue
            balls.append(np.r_[pos, radius])
            if len(balls) == count:
                break
        assert len(balls) == count
        layouts.append(np.stack(balls))
    return layouts


def file(index, key, t):
    return cache / f"{index}-{key}-{t:g}.npy"


def seed(index, k):
    return 50000 + index * 16 + k


def batch(job):
    index, key, t, balls = job
    xy, ref, target = setup(key, t)
    out = []
    for name in models:
        for k in range(1 if name == "passive" else 16):
            d = run(xy, balls, name, ref, seed(index, k))
            out.append(list(metrics(d, target).values()))
    np.save(file(index, key, t), np.array(out))
    return 1


if __name__ == "__main__":
    cache.mkdir(exist_ok=True, parents=True)
    grazing = "--grazing" in sys.argv
    layouts = generate(grazing)
    prefix = "grazing" if grazing else "random"
    start = N if grazing else 0
    save(
        prefix + "_layouts.csv",
        [
            dict(layout=i, sphere=j, x=x, y=y, z=z, radius=r)
            for i, balls in enumerate(layouts, start)
            for j, (x, y, z, r) in enumerate(balls)
        ],
    )
    jobs = [
        (i, key, t, balls)
        for t in [6] + [s for s in periods if s != 6]
        for i, balls in enumerate(layouts, start)
        for key in paths
    ]
    print("jobs", len(jobs), flush=True)
    with get_context("spawn").Pool(7) as pool:
        for n, _ in enumerate(pool.imap_unordered(batch, jobs), 1):
            if n % 36 == 0:
                print(n, flush=True)
