"""Offline circle trial with nonlinear rigid-link rollouts for MPC."""

import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import numpy as np

from mpc_path import ACQUIRE, CAP, HERE, PERIOD, PRELOAD, RADIUS, RATE, reference

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "numeric-rigidlink"))
from solvers.overdamped import OverdampedSpiRob

HZ = 60
UPDATE = 15
AHEAD = 45
FD_STEP = 0.05
HEIGHT = -249.9
BASELINE_AMPLITUDE = 0.113
BASELINE_LEAD_S = 3.55  # From the nominal unloaded arm’s second-lap phase lag.


def robot(stiffness_scale=1.0):
    fit = ROOT / "output_postprocessed/all_tendon_20261204/warm_start.json"
    p = json.loads(fit.read_text())["material_and_robot"]
    p.update(
        geometry_file=ROOT / "numeric-rigidlink/assets/taper_arm_geometry_joint.csv",
        tendon_gains=[1.0] * 6,
        bend_xy_ratio=1.0,
        memory_xy_ratio=1.0,
        breakaway_gain=0.0,
        sliding_threshold_ratio=1.0,
    )
    p["stiffness"] *= stiffness_scale
    angles = np.argsort(p["tendon_order"]) * np.pi / 3
    return OverdampedSpiRob(**p, substeps=4), np.column_stack(
        (np.cos(angles), np.sin(angles))
    )


def allocate(action, directions):
    return np.clip(PRELOAD + np.maximum(directions @ action, 0), PRELOAD, CAP)


def advance(model, cmd, load, desired, lag):
    cmd = cmd + np.clip(desired - cmd, -RATE / HZ, RATE / HZ)
    load = load + (-np.expm1(-1 / (HZ * lag))) * (cmd - load)
    model.advance_frame(np.broadcast_to(load * 9.80665, (4, 6)))
    return cmd, load


def forecast(observer, cmd, load, action, directions):
    model = deepcopy(observer)
    target = allocate(action, directions)
    points = []
    for k in range(1, AHEAD + 1):
        cmd, load = advance(model, cmd, load, target, 0.30)
        if k in (UPDATE, AHEAD):
            points.append(1000 * model.ends[-1])
    return np.asarray(points)


def centered_reference(t, height):
    goal = reference(t, height)
    fraction = np.clip(np.asarray(t) / ACQUIRE, 0., 1.)
    goal[..., :2] *= (fraction**2 * (3 - 2*fraction))[..., None]
    return goal


def decision(observer, cmd, sensed_load, pose, action, directions, t, height, trajectory):
    nominal = forecast(observer, cmd, sensed_load, action, directions)
    # Carry the observed output discrepancy into both horizon predictions.
    nominal_tip = 1000 * observer.ends[-1]
    error = trajectory(t + np.array([UPDATE, AHEAD]) / HZ, height) - (
        nominal + pose - nominal_tip
    )
    weight = np.array([1.0, 1.0, 0.6])
    jac = []
    for axis in np.eye(2):
        step = FD_STEP
        moved = forecast(observer, cmd, sensed_load, action + step * axis, directions)
        jac.append(((moved - nominal) * weight / step).ravel())
    J = np.stack(jac, axis=1)
    change = np.linalg.solve(J.T @ J + 25 * np.eye(2), J.T @ (error * weight).ravel())
    action = action + np.clip(change, -0.075, 0.075)
    return action / max(1.0, np.linalg.norm(action) / (CAP - PRELOAD))


def figure_eight(t, height):
    phase = 2 * np.pi * np.maximum(t - ACQUIRE, 0) / PERIOD
    return np.stack((RADIUS * np.sin(phase), RADIUS / 2 * np.sin(2 * phase),
                     np.full_like(phase, height)), axis=-1)


def trial(mode, case, out, amplitude, height, path="circle"):
    rng = np.random.default_rng(1200 + case)
    plant, directions = robot((0.95, 1.05, 1.)[case])
    observer, _ = robot()
    cmd = load = np.full(6, PRELOAD)
    trajectory = centered_reference if case == 2 else reference
    if path == "figure-eight":
        trajectory = figure_eight
    if case != 2:
        history = np.array(([0.65, 0.0], [-0.3, 0.52])[case])
        # The predictor does not see the prior pull or the plant's material state.
        for k in range(6 * HZ):
            target = allocate(history if k < 5 * HZ else np.zeros(2), directions)
            cmd, load = advance(plant, cmd, load, target, 0.38)
    obs_cmd = cmd.copy()
    obs_load = load.copy()
    action = np.zeros(2)
    samples = []
    for k in range(int((ACQUIRE + 2 * PERIOD) * HZ)):
        t = k / HZ
        xyz = plant.ends[-1] * 1000
        pose = xyz + rng.normal(0, 0.5, 3)
        sensed = np.maximum(0, load + rng.normal(0, 0.015, 6))
        goal = trajectory(t, height)
        if k % UPDATE == 0:
            if mode == "mpc":
                action = decision(
                    observer, cmd, sensed, pose, action, directions, t, height, trajectory
                )
            elif path == "figure-eight":
                action = amplitude * trajectory(t + BASELINE_LEAD_S, height)[:2] / RADIUS
            else:
                action = amplitude * reference(t + BASELINE_LEAD_S, height)[:2] / RADIUS
                if case == 2:
                    action *= np.linalg.norm(goal[:2]) / RADIUS
        samples.append([t, *xyz, *goal, *pose, *cmd, *load])
        target = allocate(action, directions)
        cmd, load = advance(plant, cmd, load, target, 0.38)
        if mode == "mpc":
            obs_cmd, obs_load = advance(observer, obs_cmd, obs_load, target, 0.30)
    data = np.array(samples)
    assert np.isfinite(data).all() and np.all(
        (data[:, 10:16] >= PRELOAD - 1e-10) & (data[:, 10:16] <= CAP + 1e-10)
    )
    out.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        out / f"{mode}_{case}.csv.gz",
        data,
        delimiter=",",
        fmt="%.6f",
        header=",".join(
            ["t", "x", "y", "z", "ref_x", "ref_y", "ref_z", "obs_x", "obs_y", "obs_z"]
            + [f"cmd_{i}" for i in range(1, 7)]
            + [f"load_{i}" for i in range(1, 7)]
        ),
        comments="",
    )
    rows = []
    for lap in (1, 2):
        group = data[
            (data[:, 0] >= ACQUIRE + (lap - 1) * PERIOD)
            & (data[:, 0] < ACQUIRE + lap * PERIOD)
        ]
        xyz = group[:, 1:4]
        xy = xyz[:, :2]
        err = xyz - group[:, 4:7]
        rmse = lambda a: np.sqrt(np.mean(a * a))
        angle = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
        rows.append(
            dict(
                mode=mode,
                case=case,
                lap=lap,
                xyz_rmse=rmse(np.linalg.norm(err, axis=1)),
                xy_rmse=rmse(np.linalg.norm(err[:, :2], axis=1)),
                height_rmse=rmse(err[:, 2]),
                radial_rmse=rmse(np.linalg.norm(xy, axis=1) - RADIUS),
                center_offset=np.linalg.norm(xy.mean(axis=0)),
                turns=(angle[-1] - angle[0]) / (2 * np.pi),
            )
        )
        if path == "figure-eight":
            row = rows[-1]
            del row["radial_rmse"], row["turns"]
            row["mid_crossing_xy_mm"] = np.linalg.norm(xy[len(xy)//2])
            row["right_lobe_xy_rmse"] = rmse(np.linalg.norm(err[:len(xy)//2,:2],axis=1))
            row["left_lobe_xy_rmse"] = rmse(np.linalg.norm(err[len(xy)//2:,:2],axis=1))
    with (out / f"{mode}_{case}_metrics.csv").open("w") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print(rows, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["radial", "mpc"])
    p.add_argument("case", type=int, nargs="?", default=2, choices=(0, 1, 2), help="2 starts straight below the base; 0 and 1 use prior pulls")
    p.add_argument("--out", type=Path)
    p.add_argument("--path", choices=["circle", "figure-eight"], default="circle")
    p.add_argument("--amplitude", type=float, default=BASELINE_AMPLITUDE)
    p.add_argument("--height", type=float, default=HEIGHT)
    args = p.parse_args()
    folder = "figure-eight" if args.path == "figure-eight" else "original"
    trial(args.mode, args.case, args.out or HERE/"symmetric-results"/folder, args.amplitude, args.height, args.path)
