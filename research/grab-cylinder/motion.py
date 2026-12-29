"""Quantized motor commands, profile edits and release comparison."""

import numpy as np

import point_profile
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
    table, ends = profile_table(trial)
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
    # Refreshing a preview clears the draft flag, but never unlocks edited timing.
    fixed = trial.get("fixed_timing", False) or trial.get("profile_edited", False)
    return command_table(trial["path_kgf"], fixed_timing=fixed)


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


def edited_path(trial, values, timing=None):
    """Convert edited motor-order points to timed guide-order ramps."""
    p = profile(trial)
    layout = point_profile.edit_timing(p, timing)
    old = np.asarray(p["values"])
    new = np.asarray(values, dtype=float)
    if (
        new.shape != (len(layout["ticks"]), 6)
        or not np.isfinite(new).all()
        or new.min() < 0
        or new.max() > p["peak"]
    ):
        raise ValueError("Invalid tendon targets.")
    k = layout["release"]
    if np.any(new[layout["locked"]] != old[p["locked"]]) or np.any(new[k] != new[k - 1]):
        raise ValueError("Keep preload fixed and hold targets linked.")
    durations = np.diff(layout["ticks"]) / rig.RATE
    if np.any(durations > 30):
        raise ValueError("Keep each ramp within 30 s. Add a control point to split a longer ramp.")
    return np.column_stack((new[1:, MAPPING], durations))
