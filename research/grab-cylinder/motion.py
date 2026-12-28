"""Quantized motor commands, profile edits and release comparison."""

import numpy as np

import rig
from path_rollout import SUB, command_table
from policy import MAPPING


def return_rank(trial):
    """Compare only releases of the same grasp, using the fitted starting shape."""
    p = trial["prediction"]
    rest = p["rest"]
    return (
        not trial["route_clear"],
        not trial["path_ok"],
        not p["admissible"],
        not rest["ready"],
        sum(trial.get("return_errors_mm", [])),
        rest["return_rms_mm"] + 0.25 * rest["return_tip_mm"],
        trial["stop"],
    )


def motor_table(cfg, trial):
    """Use the exact absolute guide commands selected by the planner."""
    if cfg["speed"] != trial["speed"]:
        raise ValueError("Speed changed. Plan again at the new speed.")
    table, ends = command_table(trial["path_kgf"])
    # Commands are indexed from zero, rollout boundaries are exclusive.
    ticks = ends // SUB - 1
    if (
        table.max() > cfg["target_limit_kgf"] + 1e-9
        or abs(np.diff(table, axis=0)).max() * rig.RATE > cfg["slew_kgf_s"] + 1e-9
    ):
        raise ValueError("Selected motion exceeds the experiment limits.")
    return table, dict(
        start=0,
        hold=trial["hold"],
        release=trial["release"],
        stop=len(table),
        knots=[0, *ticks.tolist()],
    )


def profile_table(trial):
    # Drafts keep the original knot times even when a ramp exceeds rig limits.
    return command_table(trial["path_kgf"], fixed_timing=trial.get("profile_edited", False))


def profile(trial):
    table, ends = profile_table(trial)
    ticks = [0, *(ends // SUB - 1).tolist()]
    return dict(
        ticks=ticks,
        values=table[ticks].tolist(),
        release=ticks.index(trial["release"]),
        locked=[0, len(ticks) - 2, len(ticks) - 1],
        floor=0,
        peak=rig.POINT_TARGET,
        slew=rig.POINT_SLEW * trial["speed"],
    )


def edited_path(trial, values):
    """Accept only motor-order knot edits, preserving the simulated timing."""
    p = profile(trial)
    old = np.asarray(p["values"])
    new = np.asarray(values, dtype=float)
    if (
        new.shape != old.shape
        or not np.isfinite(new).all()
        or new.min() < 0
        or new.max() > p["peak"]
    ):
        raise ValueError("Invalid tendon targets.")
    k = p["release"]
    if np.any(new[p["locked"]] != old[p["locked"]]) or np.any(new[k] != new[k - 1]):
        raise ValueError("Keep preload fixed and hold targets linked.")
    path = np.array(trial["path_kgf"], dtype=float)
    path[:, :6] = new[1:, MAPPING]
    path[:, 6] = np.diff(p["ticks"]) / rig.RATE
    return path
