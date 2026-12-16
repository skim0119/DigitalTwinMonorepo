"""Protocol-balanced, paired held-out evaluation. Never select on validation."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from engine import CONFIG, Trial, groups

METRICS = [
    "body_mm",
    "body_deg",
    "tip_mm",
    "tip_deg",
    "change_mm",
    "tail_mm",
    "deep_mm",
    "fixed_mm",
    "tip_reduced_mm",
    "excursion_tail_mm",
]


def save(dest, rows):
    with dest.open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def reduce_table(rows, keys, sd=False):
    """Average the levels in order. Each seed is an independent fit, not a trial."""
    result = []
    for label in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        subset = [r for r in rows if tuple(r[k] for k in keys) == label]
        record = dict(zip(keys, label))
        record["n"] = len(subset)
        for k in METRICS:
            values = [r[k] for r in subset if r[k] != ""]
            record[k] = np.mean(values) if values else ""
            if sd:
                record[k + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else ""
        result.append(record)
    return result


def read_candidates(folder, split, seeds):
    train = {k for k, v in split.items() if v[0] == "train"}
    candidates = [dict(law="frozen", seed=0, weights=[0.0] * 33)]
    for law in ("affine", "neural"):
        for seed in seeds:
            path = folder / f"{law}-{seed}.json"
            c = json.loads(path.read_text())
            log = path.with_suffix(".jsonl").read_text().splitlines()
            if (
                len(log) != c["budget"] + 1
                or c["law"] != law
                or c["seed"] != seed
                or set(c["train"]) != train
                or c["loss"] != min(json.loads(r)["loss"] for r in log)
            ):
                raise ValueError(f"Incomplete search or incorrect data split in {path}")
            candidates.append(c)
    if len({(c["population"], c["budget"]) for c in candidates[1:]}) != 1:
        raise ValueError("Unmatched search budgets")
    return candidates


def drop_channel(c, channel):
    """Zero an entire output including its bias, restoring that Case 13 term."""
    x = np.array(c["weights"])
    x[21 + 4 * channel : 25 + 4 * channel] = 0
    return dict(
        c, weights=x.tolist(), variant=["no_elastic", "no_memory", "no_yield"][channel]
    )


def rms(sq, w):
    return np.sqrt(w @ sq / w.sum()) if w.sum() > 0 else ""


def score(t, meta, reduced, c):
    which = c.get("variant", c["law"])
    err, p = t.rollout(c["law"], c["weights"])
    if not np.isfinite(p).all() or not np.isfinite(err).all():
        raise ValueError(f"Invalid prediction for {t.name}")
    d = p[:, 1, :3] - t.tip
    sq = (d * d).sum(1)
    delta = d[t.i] - d[t.j]
    disp2 = ((t.tip - t.p0[1]) ** 2).sum(1)
    vals = [
        *err,
        rms((delta * delta).sum(1), t.w2),
        rms(sq, t.tail),
        rms(sq, t.w * (disp2 >= 150**2)),
        rms(disp2, t.w),
        rms(sq, reduced),
        rms(((p[:, 1, :3] - t.p0[1]) ** 2).sum(1), t.tail),
    ]
    part, size, protocol = meta
    return dict(
        law=which,
        seed=c["seed"],
        split=part,
        regime=size,
        protocol=protocol,
        trial=t.name,
        **dict(zip(METRICS, vals)),
    )


def sensitivity(data):
    weights = {}
    with (data / "quality.csv").open() as file:
        for r in csv.DictReader(file):
            (path,) = (data.parent / "processed").glob(
                "*/" + Path(r["filename"]).stem + ".csv"
            )
            with path.open() as f:
                weights[r["name"]] = np.array(
                    [
                        float(a["tip_suggested_weight"])
                        for a in csv.DictReader(f)
                        if a["after_preload"] == "1"
                    ]
                )
    return weights


def evaluate(data, folder, out, seeds, workers):
    split = groups(data)
    candidates = read_candidates(folder, split, seeds)
    out.mkdir(exist_ok=True, parents=True)
    # Save selected checkpoints before looking at any validation scores.
    selected = {
        law: min(
            [c for c in candidates if c["law"] == law], key=lambda c: c.get("loss", 0)
        )
        for law in ("frozen", "affine", "neural")
    }
    (out / "selected.json").write_text(json.dumps(selected, indent=2) + "\n")
    save(
        out / "split.csv",
        [
            dict(
                trial=n,
                split=v[0],
                regime=v[1],
                protocol=v[2],
                sha256=sha256((data / (n + ".npz")).read_bytes()).hexdigest(),
            )
            for n, v in split.items()
        ],
    )
    save(
        out / "training.csv",
        [
            {
                k: c[k]
                for k in ("law", "seed", "generation", "loss", "population", "budget")
            }
            for c in candidates[1:]
        ],
    )
    (out / "case13.sha256").write_text(
        sha256(CONFIG.read_bytes()).hexdigest() + "  case13.json\n"
    )
    trials = {n: Trial(data, n) for n in split}
    weights = sensitivity(data)
    drop = [
        drop_channel(c, i) for c in candidates if c["law"] == "neural" for i in range(3)
    ]
    with ThreadPoolExecutor(workers) as pool:
        jobs = []
        for n, t in trials.items():
            reduced = t.w * weights[n] if n in weights else t.w
            for c in candidates + (drop if split[n][0] == "validation" else []):
                jobs.append(pool.submit(score, t, split[n], reduced, c))
        rows = [j.result() for j in jobs]
    save(out / "trials.csv", rows)
    # Do not combine the four raw repeats and their average as independent samples.
    protocol = reduce_table(rows, ["law", "seed", "split", "regime", "protocol"])
    by_seed = reduce_table(protocol, ["law", "seed", "split", "regime"])
    summary = reduce_table(by_seed, ["law", "split", "regime"], True)
    save(out / "by_seed.csv", by_seed)
    save(
        out / "by_protocol.csv",
        reduce_table(protocol, ["law", "split", "regime", "protocol"], True),
    )
    save(out / "summary.csv", summary)
    save(
        out / "selected_scores.csv",
        [
            r
            for r in by_seed
            if r["law"] in selected and r["seed"] == selected[r["law"]]["seed"]
        ],
    )
    save(
        out / "all_gentle_checks.csv",
        reduce_table(
            reduce_table(
                [
                    r
                    for r in rows
                    if r["law"] in selected
                    and r["regime"] == "small"
                    and r["split"] != "train"
                ],
                ["law", "seed"],
            ),
            ["law"],
            True,
        ),
    )
    for r in summary:
        if r["split"] == "validation":
            print(
                r["law"],
                r["regime"],
                *[
                    round(r[key], 3) if r[key] != "" else "-"
                    for key in (
                        "tip_mm",
                        "tip_mm_sd",
                        "tip_deg",
                        "change_mm",
                        "tail_mm",
                        "deep_mm",
                    )
                ],
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "folder", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[113, 271, 439])
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    evaluate(a.data, a.folder, a.out, a.seeds, a.workers)
