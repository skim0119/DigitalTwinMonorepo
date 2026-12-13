"""Stress-test two contacts at different depths but similar phase."""

import csv
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from relocation import MODES, trial
from study import body, score


def paired():
    rng = np.random.default_rng(44372)
    while True:
        i = rng.integers(170, 430)
        sites = np.zeros((3, 4))
        for j, node in enumerate((rng.integers(11, 14), rng.integers(18, 21))):
            x, y, z, r = body[0, i + rng.integers(-15, 16), node]
            radius = rng.uniform(10, 17)
            a = 1 + rng.uniform(-0.65, 0.65) * (r + radius) / np.hypot(x, y)
            sites[j] = [a * x, a * y, z, radius]
        if np.linalg.norm(sites[0, :3] - sites[1, :3]) <= sites[:, 3].sum():
            continue
        passive = trial(sites, "pair", "passive", 0)[-1]
        if np.any(passive[0] == 2):
            yield sites


def run(item):
    i, sites = item
    result = []
    for m in MODES:
        a, loads, w, n, s, contacts = trial(sites, "pair", m, 91000 + i, i in (0, 59))
        if i in (0, 59):
            from study import free

            np.savez_compressed(
                ("build/pair_" if i == 0 else "build/failure_") + m + ".npz",
                rows=a,
                loads=loads,
                weights=w,
                nodes=n,
                scene=s,
                free=free[0],
            )
        for lap, q in enumerate(score(a)):
            result.append(
                [
                    i,
                    m,
                    lap + 1,
                    *q[:7],
                    *loads[lap, :, :2].sum(0),
                    (contacts[lap] == 2).sum(),
                ]
            )
    return result


if __name__ == "__main__":
    stream = paired()
    sites = np.stack([next(stream) for _ in range(64)])
    np.savetxt(
        "pairs.csv",
        sites[:, :2].reshape(64, -1),
        delimiter=",",
        header="Ax,Ay,Az,Ar,Bx,By,Bz,Br",
        comments="",
    )
    with ThreadPoolExecutor(max_workers=4) as pool, open("cluster.csv", "w") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            "site mode lap impulse peak xy radius turns variation tension A B joint_steps".split()
        )
        for rows in pool.map(run, enumerate(sites)):
            writer.writerows(rows)
