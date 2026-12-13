"""Fresh placements, noisy free calibration, actual stiffness perturbation."""

from study import DEFAULT, sim, score, cases
import csv
import numpy as np
from concurrent.futures import ThreadPoolExecutor

directions = np.stack(
    [np.cos(np.arange(6) * np.pi / 3), np.sin(np.arange(6) * np.pi / 3)]
).T


def test(pair):
    i, b = pair
    out = []
    for stiffness in [0.9, 1.0, 1.1]:
        par = list(DEFAULT)
        par[7] = stiffness
        ref = sim(n=1, par=par)
        gauges = ref[0, :, 10:] + np.random.default_rng(94000 + i).normal(
            0, 0.04, (600, 6)
        )
        q = np.linalg.norm(gauges @ directions / 3, axis=1).mean()
        fit = (13 / q - 0.5) / 3
        for label, mode in [
            ("passive", 0),
            ("uncalibrated", 3),
            ("calibrated", 3),
            ("continuous", 6),
            ("clear", 3),
        ]:
            params = par.copy()
            if label not in ("passive", "uncalibrated"):
                params[4] = fit / 1.42
            if label == "continuous":
                params[0] *= 0.5
                params[1] *= 0.5
            a = sim(None if label == "clear" else b, mode, 78000 + i, par=params)
            if a is None:
                continue
            metrics = score(a, ref)
            out.append([i, stiffness, label, fit, metrics[0, 0], *metrics[-1, :6]])
    return out


if __name__ == "__main__":
    with open("calibration.csv", "w") as f, ThreadPoolExecutor(max_workers=5) as pool:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "site stiffness mode fitted first impulse peak rmse radius turns variation".split()
        )
        for rows in pool.map(test, enumerate(cases(94321, 64))):
            writer.writerows(rows)
