"""Produce comparison tables and descriptive checks. Trial means carry equal weight."""

import csv
from pathlib import Path
import numpy as np

from analyze import write
from recordings import GRID, rms


def table(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def inputs():
    rows = table("scores.csv") + table("controls.csv")
    data = {}
    for row in rows:
        data.setdefault(row["trial"], {})[row["method"]] = row
    return data


def cohorts(data):
    balanced = [k for k in data if data[k]["fixed"]["complete_block"] == "True"]
    return {
        "all": list(data),
        "first_block": [k for k in balanced if k[3] == "1"],
        "balanced": balanced,
        "all_repeats": [k for k in data if "same_prep" in data[k]],
        "later": [k for k in balanced if "same_prep" in data[k]],
        "same_run_repeats": [k for k in balanced if int(k[3]) > 2],
    }


def run():
    data = inputs()
    z = np.load("predictions.npz")
    groups = cohorts(data)
    records = []
    methods = list(dict.fromkeys(m for r in data.values() for m in r))
    for group, keys in groups.items():
        for method in methods:
            if not all(method in data[k] for k in keys):
                continue
            rows = [data[k][method] for k in keys]
            main = np.array([float(r["rms_mm"]) for r in rows])
            est = np.array([float(data[k]["observer"]["rms_mm"]) for k in keys])
            records.append(
                dict(
                    cohort=group,
                    method=method,
                    n=len(rows),
                    mean_mm=main.mean(),
                    median_mm=np.median(main),
                    active_mm=np.mean([float(r["active_mm"]) for r in rows]),
                    last2_mm=np.mean([float(r["last2_mm"]) for r in rows]),
                    observer_wins=int(np.sum(est < main - 1e-8)),
                    mean_minus_observer_mm=(main - est).mean(),
                )
            )
    write("comparison.csv", records)
    pairs = table("pairs.csv")
    repeats = table("repeat.csv")
    states = table("states.csv")
    quality = table("quality.csv")
    print(
        "balanced between, within RMS displacement",
        np.mean(
            [float(r["relative_mm"]) for r in pairs if r["right"] in groups["balanced"]]
        ),
        np.mean([float(r["relative_mm"]) for r in repeats if r["balanced"] == "True"]),
    )
    print("max strain / onset", max(float(r["observer_ratio"]) for r in states))
    assert all(float(r["observer_flow_deg"]) == 0 for r in states)
    print("fresh observations", sum(int(r["n"]) for r in states))
    print(
        "max step in rotation (all markers)",
        max(float(r["max_angle_step_deg"]) for r in quality),
    )
    print("nearest agrees", sum(r["nearest_same"] == "1" for r in quality))
    for group in ("all", "later"):
        for name in (
            "fixed",
            "visible",
            "observer",
            "fixed_anchored",
            "same_prep",
            "nearest",
            "mean_bias",
            "snapshot",
            "hold",
        ):
            for r in records:
                if r["cohort"] == group and r["method"] == name:
                    print(
                        group,
                        name,
                        round(r["mean_mm"], 3),
                        round(r["last2_mm"], 3),
                        r["observer_wins"],
                    )
    # Exploratory signed return. A prediction's own initial coordinate is subtracted.
    signed = []
    for k in data:
        end = z[k + "_sample_s"] >= 11.7
        delta = z[k + "_tip"][end].mean(0) - z[k + "_start"][2]
        row = dict(trial=k, measured_x_mm=delta[0], measured_y_mm=delta[1])
        for name in ("fixed", "observer", "visible"):
            p = z[k + "_" + name]
            row[name + "_x_mm"] = p[GRID >= 11.7, 0].mean() - p[0, 0]
        signed.append(row)
    write("direction.csv", signed)
    for h in "RL":
        val = np.array([r["measured_x_mm"] for r in signed if r["trial"][-2] == h])
        print("signed end x", h, len(val), val.min(), val.mean(), val.max())
    for name in ("fixed", "observer", "visible"):
        print(
            name,
            "sign matches",
            sum(r[name + "_x_mm"] * r["measured_x_mm"] > 0 for r in signed),
        )
    # Sampling sensitivity for irregular mocap and the hold transition.
    for m in ("observer", "visible", "fixed_anchored", "fixed"):
        print(m, "uniform", np.mean([float(r[m + "_uniform_mm"]) for r in quality]))
    assert (
        len(groups["all"]) == 19
        and len(groups["balanced"]) == 16
        and len(groups["later"]) == 12
    )
    for key in data:
        for m in ("fixed", "observer", "visible"):
            vals = z[key + "_" + m]
            assert vals.shape == (len(GRID), 3)
            assert (
                abs(
                    rms(vals - z[key + "_truth"])
                    - float(
                        next(q for q in quality if q["trial"] == key)[m + "_uniform_mm"]
                    )
                )
                < 1e-8
            )


if __name__ == "__main__":
    run()
