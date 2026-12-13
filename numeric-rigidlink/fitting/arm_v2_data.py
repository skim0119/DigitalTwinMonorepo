"""Load one uninterrupted arm-v2 run, register its preload pose and mask observations."""

import csv
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from rotations import rotation_exp
from solvers.overdamped import OverdampedSpiRob

# Motor-scale calibration: index in case12 model order for each native CSV channel.
NATIVE_TO_MODEL = (0, 2, 1, 3, 4, 5)
MODEL_TO_BASE_YAW = 1.7313427232190832


def tip_weights(stamps, masks, reduced):
    if stamps.dtype.kind not in "iu":
        raise ValueError("mocap stamps must be integer nanoseconds")
    pos = np.ones(len(stamps))
    ori = np.ones(len(stamps))
    for window in masks["tip_position"]["intervals"]:
        pos[(stamps >= window["start_ns"]) & (stamps <= window["end_inclusive_ns"])] = 0
    for window in masks["tip_quaternion"]:
        active = stamps >= window["start_ns"]
        end = window["end_exclusive_ns"]
        if end is not None:
            active &= stamps < end
        weight = {"exclude": 0.0, "downweight": reduced}[window["action"]]
        ori[active] = np.minimum(ori[active], weight)
    return pos, ori


def body_updates(position, quaternion):
    # The bridge can repeat one rigid body while advancing the frame clock.
    same_position = np.all(position[1:] == position[:-1], axis=1)
    same_rotation = np.all(quaternion[1:] == quaternion[:-1], axis=1)
    return np.r_[True, ~(same_position & same_rotation)]


def observation_weights(stamps, windows, reduced):
    weight = np.ones(len(stamps))
    for w in windows:
        start = np.searchsorted(stamps, w["start_ns"])
        end = np.searchsorted(stamps, w["end_inclusive_ns"], side="right")
        factor = {"downweight": reduced, "exclude": 0.0}[w["action"]]
        weight[start:end] = np.minimum(weight[start:end], factor)
    return weight


def load_run(path, params, reduced, max_step, yaw=MODEL_TO_BASE_YAW):
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["status"] != "complete":
        raise ValueError(f"{path}: incomplete recording")
    with path.open() as f:
        rows = list(csv.DictReader(f))

    def column(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in rows])

    t = column("elapsed_s")
    stamps = np.array([int(r["mocap_stamp_ns"]) for r in rows], dtype=np.int64)
    loads = (
        np.column_stack(
            [column(f"motor_{i}_load_kgf") for i in np.argsort(NATIVE_TO_MODEL)]
        )
        * 9.80665
    )
    if (
        len(t) != meta["rows"]
        or not np.isfinite(loads).all()
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(stamps) < 0)
    ):
        raise ValueError(f"{path}: invalid time or tension history")
    dt = np.diff(t, prepend=0)
    if t[0] < 0:
        raise ValueError("Negative initial elapsed time")
    inputs = (
        np.vstack((loads[0], loads[:-1])),
        loads,
        dt,
        np.ceil(dt / max_step).astype(np.int32),
    )
    wp, wq = tip_weights(stamps, meta["fitting_masks"], reduced)

    def pose(marker):
        pos = np.column_stack([column(f"{marker}_{k}_m") for k in "xyz"]) * 1000
        q = np.column_stack([column(f"{marker}_q{k}") for k in "xyzw"])
        valid = np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 1e-8)
        q[~valid] = [0, 0, 0, 1]
        return pos, Rotation.from_quat(q), valid

    base, base_q, base_ok = pose("base")
    world_to_model = Rotation.from_euler("z", -yaw) * base_q.inv()
    fresh = np.r_[True, np.diff(stamps) > 0]
    positions, rotations, weights, initial_p, initial_q = [], [], [], [], []
    markers = meta.get("markers", ["l1", "l3", "tip"])
    if markers not in (["l1", "l3", "tip"], ["l2", "tip"]):
        raise ValueError(f"{path}: unsupported marker layout")
    raw_retune = markers == ["l2", "tip"] and "averaging" not in meta
    if raw_retune:
        fresh &= body_updates(base, base_q.as_quat())
    for name in markers:
        pos, rot, valid = pose(name)
        observed = fresh
        if raw_retune:
            observed = fresh & body_updates(pos, rot.as_quat())
        if name == "tip" and "observation_masks" in meta:
            correction = meta["tip_orientation_correction"]
            if not correction["applied_to_csv"]:
                for window in correction["intervals"]:
                    active = (stamps >= window["start_ns"]) & (stamps < window["end_exclusive_ns"])
                    rot[active] = rot[active] * Rotation.from_quat(window["right_multiplier_xyzw"])
        xyz = world_to_model.apply(pos - base)
        rot = world_to_model * rot
        pw = (base_ok & np.isfinite(xyz).all(1) & observed) * (
            wp if name == "tip" else 1.0
        )
        qw = (base_ok & valid & observed) * (wq if name == "tip" else 1.0)
        if "observation_masks" in meta:
            # Supersedes legacy jump-only masks. Each field is weighted once.
            masks = meta["observation_masks"][name]
            pw = (base_ok & np.isfinite(xyz).all(1) & observed) * observation_weights(
                stamps, masks["position"], reduced
            )
            qw = (base_ok & valid & observed) * observation_weights(
                stamps, masks["orientation"], reduced
            )
        elif name == "l2":
            for window in meta["fitting_masks"].get("l2_quaternion", []):
                active = (stamps >= window["start_ns"]) & (stamps < window["end_exclusive_ns"])
                qw[active] *= reduced
        if "averaging" in meta:
            # Each run contributed at most one vote per grid point. Fully
            # excluded observations have zero support, even in a complete row.
            if reduced != meta["averaging"]["reduced_weight"]:
                raise ValueError("Rebuild the mean to change the source downweight")
            for component_weights, field in ((pw, "position"), (qw, "orientation")):
                support = column(f"{name}_{field}_support")
                if not np.isfinite(support).all() or np.any((support < 0) | (support > 1)):
                    raise ValueError(f"{path}: invalid {name} {field} support")
                component_weights *= support
        # Initial preload, before the first pull. A separate reconstruction per run.
        hold = (t >= 2) & (t <= 10)
        if not (np.any(hold & (pw > 0)) and np.any(hold & (qw > 0))):
            raise ValueError(f"{path}: missing initial {name} pose")
        initial_p.append(np.median(xyz[hold & (pw > 0)], axis=0))
        initial_q.append(rot[hold & (qw > 0)].mean().as_quat())
        positions.append(np.nan_to_num(xyz))
        rotations.append(rot.as_quat())
        weights.append(np.stack((pw, qw), axis=1))
    initial_p = np.array(initial_p)
    plant = OverdampedSpiRob(**params)
    station = np.cumsum(plant.length) * 1000
    indices = np.argmin(
        abs(station[:, None] - np.linalg.norm(initial_p, axis=1)), axis=0
    )
    tip = meta.get("tip_station_from_end", 1)
    if tip not in (1, 2):
        raise ValueError(f"{path}: invalid tip station")
    indices[-1] = len(station) - tip
    knots = np.linspace(0, 1, 3)
    x = station[:-1] / station[-2]

    def residual(coefficients):
        cx, cy = coefficients.reshape(2, 3)
        plant.rotation = rotation_exp(
            np.column_stack((np.interp(x, knots, cx), np.interp(x, knots, cy), 0 * x))
        )
        plant.update_kinematics()
        return np.r_[(plant.ends[indices] * 1000 - initial_p).ravel(), 5 * coefficients]

    solution = least_squares(residual, np.zeros(6), bounds=(-0.35, 0.35))
    residual(solution.x)
    # Rigid offsets between the mocap body and the modeled station at preload.
    frame = Rotation.from_quat(plant.orientation[indices])
    offset = frame.inv().apply(initial_p - plant.ends[indices] * 1000)
    mount = (frame.inv() * Rotation.from_quat(initial_q)).as_quat()
    # Give each protocol phase equal weight before masks, counting a held mocap
    # frame once even when multiple controller samples reference it.
    phases = np.array([r["sequence_phase"] or "initial" for r in rows])
    _, groups = np.unique(phases, return_inverse=True)
    counts = np.bincount(groups, weights=fresh)
    phase_weight = 1 / (np.maximum(counts[groups], 1) * np.count_nonzero(counts))
    return dict(
        initial=plant.rotation,
        inputs=inputs,
        indices=indices,
        offset=offset,
        mount=mount,
        pos=np.stack(positions, axis=1),
        ori=np.stack(rotations, axis=1),
        weights=np.stack(weights, axis=1) * phase_weight[:, None, None],
    )
