"""Bounded edits of a server-owned single-tip force table in motor order."""

from copy import deepcopy
from time import perf_counter

import numpy as np

import point_trial
import rig


def describe(job):
    cfg = job["config"]
    tr = job["trials"][0]
    table = np.asarray(job["targets"])
    prep = tr.get("prepare_ticks", 0)
    knots = list(tr["knots"])
    if prep:
        peak = int(table[:prep].sum(1).argmax())
        knots = [0, peak, 2 * peak, *knots]
    if (knots[0] != 0 or knots[-1] != len(table) - 1 or
            any(b <= a for a, b in zip(knots, knots[1:]))):
        raise ValueError("Invalid profile timing.")
    # A single adjustment moves both ends of the flat grasp plateau.
    release = knots.index(tr["release"])
    locked = {0, len(knots)-2, len(knots)-1}
    if prep:
        locked.update((2, 3))
    return dict(ticks=knots, values=table[knots].tolist(), locked=sorted(locked),
                release=release, floor=rig.PRELOAD, peak=cfg["target_limit_kgf"],
                total=cfg["total_target_kgf"], slew=cfg["slew_kgf_s"] * cfg["speed"])


def rebuild(job, values):
    profile = describe(job)
    original = np.asarray(profile["values"])
    edited = np.asarray(values, dtype=float)
    if edited.shape != original.shape or not np.isfinite(edited).all():
        raise ValueError("Provide six finite target forces at every control point.")
    delta = edited - original
    k = profile["release"]
    if np.any(delta[profile["locked"]]) or not np.allclose(delta[k], delta[k-1], atol=1e-8, rtol=0):
        raise ValueError("Keep preload fixed and hold targets linked.")
    # Add corrections instead of resampling the original, including adapted ramps.
    table = np.array(job["targets"], dtype=float)
    for i in range(6):
        table[:, i] += np.interp(np.arange(len(table)), profile["ticks"], delta[:, i])
    if table.min() < rig.PRELOAD-1e-8 or table.max() > profile["peak"]+1e-8:
        raise ValueError("Tendon target outside force limits.")
    if table.sum(1).max() > profile["total"]+1e-8:
        raise ValueError("Combined tension exceeds the profile limit.")
    if abs(np.diff(table, axis=0)).max()*rig.RATE > profile["slew"]+1e-6:
        raise ValueError("Ramp too steep. Reduce the force change.")
    return table


def simulate(job, values):
    started = perf_counter()
    table = rebuild(job, values)
    old = job["trials"][0]
    tr = deepcopy(old)
    search = point_trial.Search(job["config"], job["snapshot"])
    search.goal = old["goal"]
    table, tr, poses = search.verify(table, tr, old["approach"], 1, 1)
    for friction in (0.99, 1.01):
        search.verify(table, tr.copy(), old["approach"], 1, friction)
    for speed in (0.9, 1.1):
        search.check_rate(table, tr, speed)
    tr.update(goal_id=old["goal_id"], repetition=old["repetition"],
              edited_from=job["session"])
    revised, poses = search.pid_job(table, tr, poses, started)
    revised["setup"] = job["setup"]
    rig.validate(revised)
    return revised, poses
