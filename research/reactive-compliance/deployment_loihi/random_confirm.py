"""Repeat each selected feasible speed on fresh noise. Never search again."""

from multiprocessing import get_context
import csv
import numpy as np
from random_field import generate, root, save, run, setup, metrics, periods, models
from random_report import envelope, CAP


def repeat(job):
    row, balls = job
    i = int(row["layout"])
    mode = row["controller"]
    speed = float(row["sweeps_min"])
    if not speed:
        return dict(**row, confirmed_min=0, tested=0, passed=0)
    sec = min(periods, key=lambda t: abs(t - 60 / speed))
    xy, ref, target = setup(row["path"], sec)
    reps = 1 if mode == "passive" else 32
    trials = np.array(
        [
            list(
                metrics(run(xy, balls, mode, ref, 100000 + 32 * i + k), target).values()
            )
            for k in range(reps)
        ]
    )
    passes = int((envelope(trials) <= CAP).sum())
    return dict(
        **row,
        confirmed_min=speed if passes >= 0.9 * reps else 0,
        tested=reps,
        passed=passes,
    )


if __name__ == "__main__":
    layouts = generate() + generate(True)
    with get_context("spawn").Pool(6) as pool:
        for cohort in ["random", "grazing"]:
            with (root / f"{cohort}_limits.csv").open() as fp:
                rows = pool.map(
                    repeat,
                    [(r, layouts[int(r["layout"])]) for r in csv.DictReader(fp)],
                    chunksize=2,
                )
            save(f"{cohort}_confirm.csv", rows)
            for name in models:
                v = np.array(
                    [r["confirmed_min"] for r in rows if r["controller"] == name]
                )
                print(cohort, name, (v > 0).sum(), v.mean(), flush=True)
