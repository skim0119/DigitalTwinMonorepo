"""Reconstruct total material curvature with a straight, zero-curvature reference."""

import argparse
import csv
import gzip
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "research/smoothing-measured-data"))
from reconstruct import preprocess, make_rod, solve_frames, SmoothingOptions  # noqa: E402

BODIES = ("arm_base", "arm_L1", "arm_L3", "arm_tip")
LINKS = np.array([3, 11, 20])
GEOMETRY = ROOT / "numeric-rigidlink/assets/taper_arm_geometry_joint.csv"


def reconstruct_file(path, output):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        rows = list(csv.DictReader(f))

    def column(key):
        return np.array([float(row[key]) if row[key] else np.nan for row in rows])

    t = column("elapsed_s")
    poses = np.stack(
        [
            np.column_stack(
                [
                    column(f"{body}_{axis}")
                    for axis in ("x_m", "y_m", "z_m", "qx", "qy", "qz", "qw")
                ]
            )
            for body in BODIES
        ],
        axis=1,
    )
    ok = np.isfinite(poses).all(axis=(1, 2)) & (
        np.linalg.norm(poses[:, :, 3:], axis=2) > 0.1
    ).all(axis=1)
    centers, frames, flips = preprocess(poses[ok], bodies=BODIES)
    ts = np.arange(0.5, np.floor(t[-1] * 2) / 2 + 0.01, 0.5)
    ix = np.array([np.argmin(abs(t[ok] - s)) for s in ts])
    if np.max(abs(t[ok][ix] - ts)) > 0.12:
        raise ValueError("Pose gap near reconstruction sample")
    with GEOMETRY.open(encoding="utf-8-sig") as f:
        distances = np.array(
            [
                float(r["Measured distance"]) / 1000
                for r in csv.DictReader(f)
                if r["Link"] != "Base"
            ]
        )
    # The reference is defined by geometry and carries no information from the captures.
    straight = np.zeros((1, 3, 3))
    straight[0, :, 2] = -distances[LINKS - 1]
    directors = np.broadcast_to(np.diag([1.0, -1.0, -1.0]), (1, 3, 3, 3)).copy()
    rod, nodes, mids = make_rod(GEOMETRY, straight, directors, 1e6, links=LINKS)
    np.testing.assert_allclose(rod.rest_kappa, 0, atol=1e-8)
    options = SmoothingOptions(
        max_iterations=1200,
        step_size=1.5e-4,
        relative_tolerance=1e-5,
        position_weight=1e6,
        director_weight=1e3,
        argument_weight=0.2,
        max_outer_iterations=5,
        outer_relative_tolerance=0.001,
        fit_base_shear_stretch=True,
        regularize_relative_to_rest=False,
    )
    results = solve_frames(
        rod, nodes, mids, centers[ix], frames[ix], options, links=LINKS
    )
    kappa = np.array([r.kappa.T for r in results])
    pred = np.array([r.position[:, LINKS].T for r in results])
    rotation_error = []
    for r, observed in zip(results, frames[ix]):
        fitted = Rotation.from_matrix(r.director[:, :, LINKS - 1].transpose(2, 1, 0))
        rotation_error.append(
            np.degrees((fitted.inv() * Rotation.from_matrix(observed)).magnitude())
        )
    loads = []
    for i in range(1, 7):
        ft, fv = column(f"tendon_{i}_sample_s"), column(f"tendon_{i}_load_kgf")
        valid = np.isfinite(ft) & np.isfinite(fv)
        index = np.searchsorted(ft[valid], ts, side="right") - 1
        if index.min() < 0 or np.max(ts - ft[valid][index]) > 0.5:
            raise ValueError("missing measured load history")
        loads.append(fv[valid][index])
    # Average local angular bending per joint in each observed interval.
    joint_rot = np.degrees(kappa[:, :, :2] * np.diff(mids)[None, :, None])
    bends = np.stack(
        [joint_rot[:, i:j].mean(axis=1) for i, j in [(0, 2), (2, 10), (10, 19)]], axis=1
    )
    np.savez_compressed(
        output,
        t=ts,
        kappa=kappa,
        mids=mids,
        bends=bends,
        load=np.array(loads).T,
        markers=centers[ix] * 1000,
        position_error=np.linalg.norm(pred - centers[ix], axis=2) * 1000,
        orientation_error=rotation_error,
    )
    print(
        "half-turn corrections",
        flips,
        "complete frames",
        ok.sum(),
        "/",
        len(t),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    reconstruct_file(a.input, a.output)
