"""Paired, fixed-budget CMA-ES. No validation scores enter this process."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import time
import cma
import numpy as np
from engine import groups, Trial

WEIGHTS = np.array([0.1, 0.03, 0.55, 0.04, 0.15, 0.13])
FLOOR = {"large": [4, 5, 20, 50, 8, 20], "small": [1, 1, 2, 1, 0.5, 2]}


def training_data(folder):
    split = groups(folder)
    names = [k for k, v in split.items() if v[0] == "train"]
    runs = [Trial(folder, n) for n in names]
    mass = []
    floors = []
    for n in names:
        _, size, protocol = split[n]
        kinds = {split[j][2] for j in names if split[j][1] == size}
        repeats = sum(split[n] == split[j] for j in names)
        mass.append(0.5 / (len(kinds) * repeats))
        floors.append(FLOOR[size])
    return runs, np.array(mass), np.array(floors)


def train(args):
    args.out.mkdir(parents=True, exist_ok=True)
    runs, mass, floor = training_data(args.data)
    names = [r.name for r in runs]
    order = sorted(range(len(runs)), key=lambda i: -runs[i].t[-1])
    with ThreadPoolExecutor(args.workers) as pool:

        def batch(law, xs):
            jobs = {
                (k, i): pool.submit(runs[i].metrics, law, x)
                for i in order
                for k, x in enumerate(xs)
            }
            return np.array(
                [
                    [jobs[k, i].result() for i in range(len(runs))]
                    for k in range(len(xs))
                ]
            )

        base = batch("frozen", [np.zeros(33)])[0]
        if not np.isfinite(base).all():
            raise ValueError("Missing observations in objective")
        scale = np.maximum(floor, base)
        for seed in args.seeds:
            for law in ["affine", "neural"]:
                path = args.out / f"{law}-{seed}"
                if path.with_suffix(".json").exists():
                    raise FileExistsError(path)
                rng = np.random.default_rng(seed)
                initial = np.r_[rng.normal(0, 0.48, 21), np.zeros(12)]

                def loss(err, x):
                    if not np.isfinite(err).all():
                        return 1e6
                    return float(
                        mass @ ((err / scale) ** 2 @ WEIGHTS) + 0.003 * np.mean(x * x)
                    )

                es = cma.CMAEvolutionStrategy(
                    initial, 0.16, dict(seed=seed, popsize=args.population, verbose=-9)
                )
                start = time.monotonic()
                best = np.inf
                with path.with_suffix(".jsonl").open("x") as log:
                    for g in range(args.generations + 1):
                        xs = es.ask() if g else [initial]
                        table = batch(law, xs) if g else base[None, :, :]
                        losses = [loss(e, x) for e, x in zip(table, xs)]
                        if g:
                            es.tell(xs, losses)
                        i = int(np.argmin(losses))
                        now = time.monotonic() - start
                        record = dict(
                            law=law,
                            seed=seed,
                            generation=g,
                            elapsed_s=now,
                            loss=losses[i],
                            weights=xs[i].tolist(),
                            scores=table[i].tolist(),
                        )
                        if losses[i] < best:
                            best = losses[i]
                            cfg = dict(
                                **record,
                                train=names,
                                population=args.population,
                                budget=args.generations,
                            )
                            path.with_suffix(".tmp").write_text(
                                json.dumps(cfg, indent=2, allow_nan=False) + "\n"
                            )
                            path.with_suffix(".tmp").replace(path.with_suffix(".json"))
                        print(json.dumps(record), file=log, flush=True)
                        print(law, seed, g, round(now, 1), round(best, 6), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--seeds", type=int, nargs="+", default=[113, 271, 439])
    p.add_argument("--population", type=int, default=12)
    p.add_argument("--generations", type=int, default=48)
    train(p.parse_args())
