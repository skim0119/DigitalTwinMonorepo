"""Check invariants, assess calibration shifts and score the homing actions."""

import argparse
import json
import time
from pathlib import Path
import numpy as np

import evaluate as ev


def error(v):
    return ev.mse_vector(np.rad2deg(v))


def audit(path):
    def load(file):
        with np.load(path / (file + ".npz")) as f:
            return dict(f)

    a = load("reset")
    c = load("controls")
    lib = load("full-release")
    cases = load("read_cases")
    cal = load("calibration_cases")
    grid = load("yield")
    np.testing.assert_allclose(a["theta"], grid["params"][189:])
    np.testing.assert_allclose(a["inferred"], cal["25+29_estimate"], atol=1e-9)
    np.testing.assert_allclose(c["same_poses"], lib["shape"][768:960], atol=1.0e-10)
    np.testing.assert_allclose(
        np.degrees(c["same_linear"]),
        cases["release_linear_30_768_est"][:192],
        atol=1.0e-10,
    )
    assert np.abs(c["null_rest"]).max() == 0
    before = error(a["rest"])
    residual = np.degrees(np.linalg.norm(a["oracle_final"], axis=-1))
    peak = np.degrees(np.linalg.norm(a["oracle_input"], axis=-1))
    saturated = peak >= 30 - 1.0e-8
    active = (peak > 0) & ~saturated
    bound = 30 / 2**13
    assert np.any(active) and residual[active].max() <= bound + 1.0e-9
    inverse = dict(
        active=int(active.sum()),
        saturated=int(saturated.sum()),
        bound=bound,
        worst=residual[active].max(),
        saturation_fraction=np.sum(residual[saturated] ** 2) / np.sum(residual**2),
    )
    results = {}
    for k in [key[:-6] for key in a if key.endswith("_final")]:
        end = error(a[k + "_final"])
        command = np.rad2deg(np.linalg.norm(a[k + "_input"], axis=-1))
        assert command.max() <= 30.00001
        trace = a[k + "_poses"]
        results[k] = dict(
            rms=ev.rms(end),
            ci=ev.interval(end),
            improved=int(np.sum(end < before - 1e-12)),
            worse=int(np.sum(end > before + 1e-12)),
            mean_total_flow=np.rad2deg(a[k + "_path"]).sum(1).mean(),
            tip_angle=ev.rms(error(trace[:, -1:, 3:])),
            versus_calibrated=ev.interval(end, error(a["calibrated_final"])),
            peak=float(command.max()),
        )

    # Exploratory readout check. Last 128 bank members are withheld from the
    # nearest-history statistic only. They remain in the state estimator.
    def tip(pose):
        return ev.features(pose, channels="tip")

    ref = tip(lib["shape"][:640])

    def distance(x):
        return np.maximum(0.0, (x**2).sum(1) - 2 * ev.scores(x, ref).max(1))

    hold = tip(lib["shape"][640:768])
    threshold = np.sort(
        distance(hold + np.random.default_rng(1701).standard_normal(hold.shape))
    )[122]
    diagnostic = dict(
        threshold=threshold,
        reset_flagged=int(sum(distance(tip(a["readout"])) > threshold)),
    )
    for k in ["same", "null", "mid", "slow", "long"]:
        pose = c[k + "_poses"]
        noisy = (
            pose + np.random.default_rng(2026).standard_normal(pose.shape) * ev.SIGMA
        )
        flag = distance(tip(noisy)) > threshold
        e = error(c[k + "_linear"] - c[k + "_rest"])
        diagnostic[k] = dict(
            affine=ev.rms(e),
            library=ev.rms(error(c[k + "_bayes"] - c[k + "_rest"])),
            flagged=int(flag.sum()),
            retained_rms=ev.rms(e[~flag]) if not flag.all() else None,
        )
    read_stats = {}
    for key in ["rest", "angle", "position"]:

        def vals(method):
            return cases[f"release_{method}_30_768_{key}"][:192]

        read_stats[key] = dict(
            affine_ci=ev.interval(vals("linear")),
            affine_minus_prior=ev.interval(vals("linear"), vals("prior")),
            affine_minus_library=ev.interval(vals("linear"), vals("full")),
            affine_minus_relaxed=ev.interval(vals("linear"), vals("relaxed")),
        )
    read_stats["spiral_minus_release"] = ev.interval(
        cases["spiral_full_30_768_rest"][:192], cases["release_full_30_768_rest"][:192]
    )
    read_stats["worst_rho"] = max(
        float(np.load(path / f"full-{key}.npz")["rho"].max()) for key in ev.PROBES
    )
    read_stats["affected_joints_1based"] = (
        np.flatnonzero(np.max(np.abs(lib["rest"][768:960]), axis=(0, 2)) > 1.0e-12) + 1
    ).tolist()
    read_stats["per_distal"] = ev.rms(
        error(c["same_linear"][:, 14:] - c["same_rest"][:, 14:])
    )
    read_stats["timing_ms"] = benchmark(lib)
    y = a["theta"][:, 0]
    read_stats["yield_vs_repeat27"] = ev.interval(
        (a["inferred"][:, 0] - y) ** 2, (cal["27+27_estimate"][:, 0] - y) ** 2
    )
    return dict(homing=results, diagnostic=diagnostic, read=read_stats, inverse=inverse)


def benchmark(lib):
    x = ev.features(lib["shape"][:768])
    center = x.mean(0)
    x -= center
    targets = np.hstack(
        [
            lib["rest"][:768].reshape(768, -1),
            lib["future"][:768, :, -1].reshape(768, -1),
        ]
    )
    shift = targets.mean(0)
    transform = np.linalg.solve(
        x.T @ x + 767 * np.eye(x.shape[1]), x.T @ (targets - shift)
    )
    runtime = []
    for i in range(1100):
        q = 768 + i % 192
        pose = lib["shape"][q : q + 1]
        t = time.perf_counter_ns()
        _ = shift + (ev.features(pose) - center) @ transform
        runtime.append((time.perf_counter_ns() - t) / 1.0e6)
    return np.quantile(runtime[100:], [0.5, 0.95]).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    root = parser.parse_args().path
    output = json.dumps(audit(root), indent=2, allow_nan=False)
    print(output)
    (root / "audit.json").write_text(output + "\n")
