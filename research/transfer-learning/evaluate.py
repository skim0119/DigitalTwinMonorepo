"""Balanced nested calibration budgets with out-of-fold trajectory scores."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data/transfer-learning"
BUDGETS = (0, 4, 8, 16, 32, 64, 80)


def statistics(a, weights, bias):
    x, p, y = a[:, :-12], a[:, -12:-3], a[:, -3:]
    hidden = np.tanh(x @ weights + bias)
    features = np.column_stack((x[:, :24], hidden - hidden[0]))
    # Direct and residual fits use identical information and capacity.
    z = np.column_stack((features, y, y - p[:, 3:6]))
    errors = np.mean(((y[:, None] - p.reshape(-1, 3, 3)) ** 2).sum(2), 0)
    return z.T @ z / len(z), errors


def fit(stats, prior):
    gram, rhs = stats[:-6, :-6], stats[:-6, -6:]
    return prior + np.linalg.solve(gram + .1 * np.eye(len(gram)), rhs - gram @ prior)


def scores(stats, model):
    v = np.vstack((model, -np.eye(6)))
    mse = np.sum((stats @ v) * v, axis=1)
    return np.sqrt(np.maximum(0, mse.reshape(-1, 2, 3).sum(2)))


def gain_errors(a, weights, bias, model):
    """Hold the learned correction fixed while varying effective force gain."""
    x, p, y = a[:, :-12], a[:, -12:-3], a[:, -3:]
    h = np.tanh(x @ weights + bias)
    correction = np.column_stack((x[:, :24], h - h[0])) @ model[:, 3:]
    return np.mean(((y[:, None] - correction[:, None] - p.reshape(-1, 3, 3))**2).sum(2), 0)


def splits(rng):
    groups = np.arange(100).reshape(4, 25)
    shuffled = rng.permuted(groups, axis=1)
    for fold in range(5):
        use = np.arange(25) // 5 == fold
        test = shuffled[:, use].ravel()
        train = rng.permuted(shuffled[:, ~use], axis=1).T.ravel()
        assert not np.intersect1d(train, test).size
        yield train, test


def main():
    with np.load(DATA / "replay.npz") as archive:
        ids = np.array(archive.files)
        assert len(ids) == 420
        rng = np.random.default_rng(27)
        weights = rng.normal(0, .45, (27, 128))
        bias = rng.normal(size=128)
        stats, errors = map(np.array, zip(*(statistics(a, weights, bias)
                                           for a in archive.values())))
    empty = np.zeros((len(stats[0]) - 6, 6))
    priors = {n: fit(stats[:n].sum(0), empty) for n in (170, 320)}
    with np.load(DATA / "replay.npz") as archive:
        corrected = np.array([gain_errors(archive[key], weights, bias, priors[320])
                              for key in ids[320:]])
    target, mech = stats[320:], errors[320:]
    assert np.allclose(scores(target, priors[320])[:, 1]**2, corrected[:, 1])
    source = stats[:320].sum(0)
    matched = stats[:170].sum(0)
    rows = []
    for repeat in range(10):
        for fold, (train, test) in enumerate(splits(rng)):
            for k in BUDGETS:
                cal = train[:k]
                s = target[cal].sum(0)
                gain = np.argmin(mech[cal].mean(0)) if k else 1
                pred = {"frozen": np.sqrt(mech[test, 1]),
                        "gain": np.sqrt(mech[test, gain])}
                adjusted = np.argmin(corrected[cal].mean(0)) if k else 1
                pred["hybridGain"] = np.sqrt(corrected[test, adjusted])
                pred["poolDirect"], pred["poolHybrid"] = scores(
                    target[test], fit(source + s, empty)).T
                pred["matchedDirect"], pred["matchedHybrid"] = scores(
                    target[test], fit(matched + s, empty)).T
                for n, prior in list(priors.items()) + ([(0, empty)] if k else []):
                    direct, hybrid = scores(target[test], fit(s, prior)).T
                    pred[f"direct{n}"] = direct
                    pred[f"hybrid{n}"] = hybrid
                for i, idx in enumerate(test):
                    rows.append(dict(repeat=repeat, fold=fold, k=k, session=ids[320+idx],
                                     **{key: val[i] for key, val in pred.items()}))
    names = list(rows[-1])
    with (DATA / "scores.csv").open("w") as f:
        writer = csv.DictWriter(f, names)
        writer.writeheader()
        writer.writerows(rows)
    print("k", *names[4:])
    for k in BUDGETS:
        print(k, *(round(np.mean([r.get(name, np.nan) for r in rows if r["k"] == k]), 2)
                   for name in names[4:]))
    # Conditional on the fitted models, resample trajectories, never frames or repeats.
    for k in (0, 8, 80):
        subset = [r for r in rows if r["k"] == k]
        for name in ("poolDirect", "matchedDirect", "matchedHybrid", "gain", "direct0", "hybrid0"):
            if name not in subset[0]:
                continue
            diff = {key: [] for key in ids[320:]}
            for r in subset:
                diff[r["session"]].append(r[name] - r["poolHybrid"])
            delta = np.mean(list(diff.values()), axis=1)
            draws = np.random.default_rng(7).choice(delta, (10000, 100)).mean(1)
            print(k, name, "minus poolHybrid", round(delta.mean(), 2),
                  np.percentile(draws, [2.5, 97.5]).round(2))


if __name__ == "__main__":
    main()
