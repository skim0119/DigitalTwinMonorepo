"""Paired relocation and three-sphere tests, including a B-only history control."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import csv
import numpy as np
from study import geom, sim, body, free, lib, DEFAULT, score

lib.scheduled_substeps.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 2 + [ct.c_void_p] * 5
MODES = {"passive": 0, "fixed": 2, "original": 3, "forget": 7}
N = 64


def draw():
    rng = np.random.default_rng(38601)
    while True:
        r = rng.uniform(10, 16)
        sites = []
        for center in (108, 300, 492):
            phase = center + rng.integers(-23, 24)
            x, y, z, rad = body[0, phase, rng.integers(14, 21)]
            scale = 1 + rng.uniform(-0.65, 0.65) * (r + rad) / np.hypot(x, y)
            sites.append([x * scale, y * scale, z, r])
        sites = np.array(sites)[rng.permutation(3)]
        if (
            min(
                np.linalg.norm(sites[i, :3] - sites[j, :3])
                for i, j in [(0, 1), (1, 2), (0, 2)]
            )
            <= 2 * r
        ):
            continue
        tests = [sim(b, n=1) for b in sites]
        if all(
            a is not None and a[0, :, 0].sum() > 0.015 and not a[0, -1, 1]
            for a in tests
        ):
            yield sites


def trial(sites, task, mode, seed, save=False):
    n = 14 if task in ("move", "fresh") else 10
    scene = np.zeros((n, 3, 4))
    if task in ("three", "pair"):
        scene[:] = sites
    else:
        if task == "move":
            scene[:6, 0] = sites[0]
        scene[6:, 1] = sites[1]
    rows = np.empty((n, 600, 16))
    substeps = np.zeros((n, 600, 4, 3))
    weights = np.empty((n, 600, 120), np.int8)
    nodes = np.empty((n, 600, 21, 4)) if save else None
    noise = np.random.default_rng(seed).normal(0, 0.04, (n, 600, 6))
    args = [
        geom,
        scene,
        noise,
        n,
        MODES[mode],
        np.array(DEFAULT),
        rows,
        nodes,
        substeps,
        weights,
    ]
    status = lib.scheduled_substeps(
        *(x.ctypes.data if isinstance(x, np.ndarray) else x for x in args)
    )
    if status:
        raise RuntimeError((status, task, mode, sites))
    loads = substeps.sum(axis=2)
    np.testing.assert_allclose(loads.sum(2), rows[:, :, 0], atol=1e-11)
    if not np.isfinite(rows).all() or abs(weights.astype(int)).max() > 120:
        raise RuntimeError("invalid trajectory")
    return rows, loads, weights, nodes, scene, (substeps > 0).sum(axis=-1)


def one(pair):
    i, sites = pair
    result = []
    for task in ("move", "three"):
        for label in MODES:
            seed = 81000 + i
            a, load, w, nodes, scene, contacts = trial(sites, task, label, seed, i == 0)
            if i == 0:
                np.savez_compressed(
                    f"build/{task}_{label}.npz",
                    rows=a,
                    nodes=nodes,
                    weights=w,
                    loads=load,
                    scene=scene,
                    free=free[0],
                )
            if label == "fixed":
                first = a[0]
            if label in ("original", "forget"):
                np.testing.assert_array_equal(first, a[0])
            history = np.full((len(a), 2), np.nan)
            if task == "move" and label in ("original", "forget"):
                other, _, alt, _, _, _ = trial(sites, "fresh", label, seed)
                # Same noise and same B from lap 7, only the earlier A differs.
                history[:, 0] = np.abs(w[:, -1].astype(float) - alt[:, -1]).sum(1)
                history[:, 1] = np.sqrt(
                    np.mean(
                        np.sum((a[:, :, 3:5] - other[:, :, 3:5]) ** 2, axis=2), axis=1
                    )
                )
            for j, m in enumerate(score(a)):
                result.append(
                    [
                        i,
                        task,
                        label,
                        j + 1,
                        *m[:7],
                        *load[j].sum(0),
                        *history[j],
                        np.abs(w[j, -1].astype(float)).sum(),
                        contacts[j].max(),
                    ]
                )
    return result


if __name__ == "__main__":
    stream = draw()
    sites = np.stack([next(stream) for _ in range(N)])
    np.savetxt(
        "sites.csv",
        sites.reshape(N, -1),
        delimiter=",",
        header=",".join(f"{site}_{k}" for site in "ABC" for k in "xyzr"),
        comments="",
    )
    with ThreadPoolExecutor(max_workers=4) as pool, open("relocation.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "set task mode lap impulse peak xy radius turns variation tension A B C weight_gap tip_gap magnitude max_contacts".split()
        )
        for rows in pool.map(one, enumerate(sites)):
            for row in rows:
                writer.writerow(row[:4] + [f"{x:.10g}" for x in row[4:]])
