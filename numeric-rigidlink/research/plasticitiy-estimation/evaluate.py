"""Evaluate finite history inference, probe choice and out-of-grid calibration.

Run on a directory containing the outputs of simulate.py bank and yield.
No JAX or hardware drivers are required here.
"""

import argparse
import csv
import json
from itertools import combinations_with_replacement
from pathlib import Path
from time import perf_counter_ns

import numpy as np

SIGMA = np.r_[np.full(3, 0.5), np.full(3, np.radians(0.25))]
PROBES = ["release", "preload", "spiral", *[f"pull{i}" for i in range(6)]]


def normalize(scores):
    likelihood = np.exp(scores - scores.max(-1, keepdims=True))
    return likelihood / likelihood.sum(-1, keepdims=True)


def scores(obs, lib):
    """Gaussian log likelihood up to trial-specific additive constants."""
    return obs @ lib.T - 0.5 * np.sum(lib**2, axis=1)


def features(pose, offset=False, channels="all"):
    scaled = pose / SIGMA
    if offset:
        # Marginalize constant sensor bias with prior SD equal to the noise SD.
        scaled = scaled - (1 - 1 / np.sqrt(1 + pose.shape[1])) * scaled.mean(
            1, keepdims=True
        )
    if channels == "pos":
        scaled = scaled[..., :3]
    if channels == "ori":
        scaled = scaled[..., 3:]
    if channels == "tip":
        scaled = scaled[:, :, -1]
    return scaled.reshape(len(pose), -1)


def mse_vector(err):
    return np.sum(err**2, axis=-1).mean(axis=1)


def rms(err2):
    return np.sqrt(np.mean(err2))


def interval(a, b=None):
    """Percentile bootstrap, resampling whole paired cases."""
    idx = np.random.default_rng(765).integers(0, len(a), size=(5000, len(a)))
    v = np.sqrt(a[idx].mean(1))
    if b is not None:
        v -= np.sqrt(b[idx].mean(1))
    return np.quantile(v, [0.025, 0.975]).tolist()


def save_rows(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def design_score(lib, target):
    # Stratify on history and share the same noise across candidate probes.
    rng = np.random.default_rng(14)
    x = features(lib)
    x -= x.mean(0)
    samples = np.tile(x, (4, 1))
    w = normalize(scores(samples + rng.standard_normal(samples.shape), x))
    p = target.reshape(len(lib), -1)
    var = w @ (p**2).sum(1) - ((w @ p) ** 2).sum(1)
    return np.sqrt(var.mean() / target.shape[1])


def infer(path, name, nlib, n, data, method="full", frames=30, size=None):
    size = size or nlib
    obs = data["shape"][nlib:, :frames]
    rng = np.random.default_rng(2026)
    noise = rng.standard_normal((n, 30, 3, 6))[:, :frames]
    if method.startswith("bias"):
        noise = noise + rng.standard_normal((n, 1, 3, 6))
    noisy = obs + np.tile(noise, (2, 1, 1, 1)) * SIGMA
    source = data
    if method == "relaxed":
        with np.load(path / f"relaxed-{name}.npz") as f:
            source = dict(f)
    lib = source["shape"][:size, :frames]
    offset = method == "bias-aware"
    x = features(lib, offset, method)
    y = features(noisy, offset, method)
    center = x.mean(0)
    x -= center
    y -= center
    if method == "prior":
        w = np.full((2 * n, size), 1 / size)
    elif method == "linear":
        # Empirical best affine predictor for unit whitened noise.
        w = (
            np.linalg.solve(x.T @ x + (size - 1) * np.eye(x.shape[1]), y.T).T @ x.T
            + 1 / size
        )
    else:
        w = normalize(scores(y, x))
    p = np.degrees(data["rest"])
    est = (w @ p[:size].reshape(size, -1)).reshape(2 * n, 19, 3)
    if method == "zero":
        est[:] = 0
    pred = (w @ source["future"][:size, :, -1].reshape(size, -1)).reshape(2 * n, -1, 6)
    error = pred - data["future"][nlib:, :, -1]
    stats = dict(
        rest=mse_vector(est - p[nlib:]),
        position=mse_vector(error[..., :3]),
        angle=mse_vector(np.degrees(error[..., 3:])),
    )
    return stats, est, pred


def timing(lib, p, future):
    # End-to-end online computation with a precomputed, centered design matrix.
    matrix = features(lib)
    center = matrix.mean(0)
    matrix -= center
    offset = -0.5 * np.sum(matrix**2, axis=1)
    output = np.hstack([p.reshape(len(p), -1), future[:, :, -1].reshape(len(p), -1)])
    elapsed = []
    for i in range(1100):
        obs = lib[i % len(lib) : i % len(lib) + 1]
        start = perf_counter_ns()
        w = normalize((features(obs) - center) @ matrix.T + offset)
        _ = w @ output
        elapsed.append((perf_counter_ns() - start) / 1e6)
    return np.quantile(elapsed[100:], [0.5, 0.95]).tolist()


def bank(path):
    with np.load(path / "inputs.npz") as f:
        nlib, n = int(f["bank"]), int(f["n"])
    designs = []
    rows, samples, report = [], {}, {}

    def evaluate(name, data, method="full", frames=30, size=nlib):
        stats, est, pred = infer(path, name, nlib, n, data, method, frames, size)
        label = f"{name}_{method}_{frames}_{size}"
        for k, v in dict(stats, est=est, pred=pred).items():
            samples[f"{label}_{k}"] = v
        for group, sl in [("nominal", slice(n)), ("shift", slice(n, None))]:
            row = dict(probe=name, method=method, frames=frames, size=size, group=group)
            rows.append(dict(row, **{k: rms(v[sl]) for k, v in stats.items()}))
        return label

    for name in PROBES:
        with np.load(path / f"full-{name}.npz") as f:
            data = dict(f)
        np.testing.assert_array_equal(data["end"], data["rest"])
        assert data["path"].max() == 0
        risk = design_score(data["shape"][:nlib], np.degrees(data["rest"][:nlib]))
        designs.append(
            dict(probe=name, risk=risk, rho=data["rho"].max(), path=data["path"].max())
        )
        evaluate(name, data)
        evaluate(name, data, "prior")
    save_rows(path / "design.csv", designs)
    chosen = min(designs, key=lambda x: x["risk"])["probe"]
    report.update(chosen=chosen)
    for name in dict.fromkeys([chosen, "release", "spiral"]):
        with np.load(path / f"full-{name}.npz") as f:
            data = dict(f)
        for method in [
            "pos",
            "ori",
            "tip",
            "relaxed",
            "linear",
            "bias-naive",
            "bias-aware",
        ]:
            evaluate(name, data, method)
        for frames in [1, 2, 3, 5, 10, 15, 20, 25]:
            evaluate(name, data, frames=frames)
        for size in [48, 96, 192, 384]:
            evaluate(name, data, size=size)
        if name == chosen:
            report["timing_ms"] = timing(
                data["shape"][:nlib], data["rest"][:nlib], data["future"][:nlib]
            )
            report["zero_rest"] = rms(
                mse_vector(np.degrees(data["rest"][nlib : nlib + n]))
            )
            for key in ["rest", "position", "angle"]:
                a = samples[f"{chosen}_full_30_{nlib}_{key}"][:n]
                b = samples[f"{chosen}_prior_30_{nlib}_{key}"][:n]
                report[key] = dict(
                    full_ci=interval(a),
                    prior_ci=interval(b),
                    difference_ci=interval(a, b),
                )
    save_rows(path / "read.csv", rows)
    np.savez_compressed(path / "read_cases.npz", **samples)
    return report


def calibration(path):
    with np.load(path / "yield.npz") as f:
        params, levels, b = f["params"], f["levels"], int(f["bank"])
        poses = f["poses"]
        peak = np.degrees(np.linalg.norm(f["rest"], axis=-1).max(-1))
        assert np.max(f["flow"]) == 0
        np.testing.assert_array_equal(f["end"], f["rest"])
    assert peak[:2].max() == 0 and np.ptp(poses[:2], axis=1).max() == 0
    grid, truth = params[:b], params[b:]
    n = len(truth)
    # Use separate noise for the two specimens in each pair, including repeats.
    # Within a slot share draws across amplitudes for paired comparisons.
    draws = 8
    noise = np.random.default_rng(405).normal(size=(2, draws * b, poses[0, 0].size))
    test_noise = np.random.default_rng(406).normal(size=(2, n, poses[0, 0].size))
    design, held = [], []
    for p in poses:
        x = features(p)
        x -= x[:b].mean(0)
        design.append(scores(np.tile(x[:b], (draws, 1)) + noise, x[:b]))
        held.append(scores(x[b:] + test_noise, x[:b]))
    pairs = list(combinations_with_replacement(range(len(levels)), 2))
    designs, rows, cases = [], [], {}
    for i, j in pairs:
        w = normalize(design[i][0] + design[j][1])
        var = w @ (grid[:, 0] ** 2) - (w @ grid[:, 0]) ** 2
        designs.append(
            dict(
                first=int(levels[i]),
                second=int(levels[j]),
                risk=np.sqrt(var.mean()),
                set_cost=np.mean(peak[i, :b] + peak[j, :b]),
            )
        )
    best = int(np.argmin([r["risk"] for r in designs]))
    chosen = pairs[best]
    # A separate programming decision on a reset specimen, hold target fixed.
    target = 1.0
    cost = (peak - target) ** 2

    def assess(key, w):
        estimate = w @ grid
        errors = (estimate - truth) ** 2
        pick = (w @ cost[:, :b].T).argmin(1)
        loss = cost[pick, np.arange(b, len(params))]
        cases.update(
            {
                key + "_estimate": estimate,
                key + "_choice": levels[pick],
                key + "_loss": loss,
            }
        )
        rows.append(
            dict(
                design=key,
                yield_rms=rms(errors[:, 0]),
                rate_rms=rms(errors[:, 1]),
                target_rms=rms(loss),
                target_mae=np.mean(np.sqrt(loss)),
            )
        )

    assess("prior", np.full((n, b), 1 / b))
    for i, ell in enumerate(levels):
        assess(str(ell), normalize(held[i][0]))
    for i, j in pairs:
        assess(f"{levels[i]}+{levels[j]}", normalize(held[i][0] + held[j][1]))
    a, c = chosen
    name = str(levels[a]) + "+" + str(levels[c])
    cases["weights_best"] = normalize(held[a][0] + held[c][1])
    cases["weights_high"] = normalize(held[-1][0] + held[-1][1])
    cases["weights_low"] = normalize(held[1][0] + held[1][1])
    nominal = np.argmin(cost[:, np.argmin(np.linalg.norm(grid - 1, axis=1))])
    oracle = cost[:, b:].min(0)
    cases["nominal_loss"] = cost[nominal, b:]
    cases["oracle_loss"] = oracle
    save_rows(path / "pairs.csv", designs)
    save_rows(path / "calibration.csv", rows)
    np.savez_compressed(path / "calibration_cases.npz", **cases)

    def yerr(label):
        return (cases[label + "_estimate"][:, 0] - truth[:, 0]) ** 2

    return dict(
        chosen=name,
        nominal_level=int(levels[nominal]),
        nominal_rms=rms(cost[nominal, b:]),
        oracle_rms=rms(oracle),
        yield_ci=interval(yerr(name)),
        versus_high_ci=interval(yerr(name), yerr("35+35")),
        target_ci=interval(cases[name + "_loss"]),
        target_vs_nominal_ci=interval(cases[name + "_loss"], cost[nominal, b:]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    results = dict(calibration=calibration(args.path), read=bank(args.path))
    output = json.dumps(results, indent=2)
    print(output)
    (args.path / "summary.json").write_text(output + "\n")
