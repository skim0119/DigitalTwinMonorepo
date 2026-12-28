"""Bounded edits of a server-owned single-tip force table in motor order."""

from copy import deepcopy
from uuid import uuid4

import numpy as np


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
                release=release, floor=0, peak=cfg["target_limit_kgf"],
                slew=cfg["slew_kgf_s"] * cfg["speed"])


def rebuild(job, values, gains=None):
    profile = describe(job)
    original = np.asarray(profile["values"])
    edited = np.asarray(values, dtype=float)
    if edited.shape != original.shape or not np.isfinite(edited).all():
        raise ValueError("Provide six finite target forces at every control point.")
    if edited.min() < profile["floor"] or edited.max() > profile["peak"]:
        raise ValueError("Tendon target outside force limits.")
    delta = edited - original
    k = profile["release"]
    if np.any(delta[profile["locked"]]) or not np.allclose(delta[k], delta[k-1], atol=1e-8, rtol=0):
        raise ValueError("Keep preload fixed and hold targets linked.")
    # The editor sends final knot values. Scale the original in-between
    # samples too, then add only the remaining point and preload corrections.
    gain = np.ones(6) if gains is None else np.asarray(gains, dtype=float)
    if gain.shape != (6,) or not np.isfinite(gain).all() or (gain < 0).any():
        raise ValueError("Provide a finite nonnegative gain for each tendon.")
    table = np.array(job["targets"], dtype=float)
    table *= gain
    correction = edited - original * gain
    for i in range(6):
        table[:, i] += np.interp(np.arange(len(table)), profile["ticks"], correction[:, i])
    table[profile["ticks"]] = edited
    if not np.isfinite(table).all():
        raise ValueError("Provide finite tendon targets.")
    # Interpolated edits on millikgf-rounded samples can dip just below zero.
    # Keep larger violations visible to the trajectory validator.
    table[(table < 0) & (table >= -0.001 - 1e-12)] = 0.0
    return table


def apply_targets(job, table):
    """Keep the original prediction as a reference for the edited commands."""
    revised = deepcopy(job)
    revised.setdefault("original_targets", job["targets"])
    revised.update(session=str(uuid4()), targets=table.tolist())
    revised["trials"][0].update(uuid=str(uuid4()), edited_from=job["session"],
                                profile_edited=True)
    return revised
