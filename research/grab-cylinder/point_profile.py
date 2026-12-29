"""Bounded edits of a server-owned single-tip force table in motor order."""

from copy import deepcopy
from uuid import uuid4

import numpy as np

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
                release=release, floor=0, peak=cfg["target_limit_kgf"],
                slew=cfg["slew_kgf_s"] * cfg["speed"])


def edit_timing(profile, timing):
    """Return the edited knot layout and preserve preparation and final dwell."""
    if timing is None:
        return profile
    old = profile["ticks"]
    k = profile["release"]
    if not isinstance(timing, dict):
        raise ValueError("Invalid profile timing.")
    ticks = timing.get("ticks")
    r = timing.get("release")
    first = max(profile["locked"][:-2])
    if (not isinstance(ticks, list) or type(r) is not int or
            not first + 2 <= r <= len(ticks) - 3 or
            any(type(t) is not int for t in ticks) or
            ticks[:first+1] != old[:first+1] or
            any(b <= a for a, b in zip(ticks, ticks[1:])) or
            ticks[-1] - ticks[-2] != old[-1] - old[-2] or
            ticks[-1] - ticks[r] != old[-1] - old[k] or
            ticks[r-1] > old[k-2] + 30 * rig.RATE or
            not rig.RATE <= ticks[r] - ticks[r-1] <= 30 * rig.RATE):
        raise ValueError("Keep points in order, hold for 1–30 s and preserve the final preload.")
    return dict(profile, ticks=ticks, release=r,
                locked=[*profile["locked"][:-2], len(ticks)-2, len(ticks)-1])


def phases(layout):
    ticks = layout["ticks"]
    release = ticks[layout["release"]]
    # The assessment window is the final second of the grasp plateau.
    return dict(hold=release-rig.RATE, release=release, stop=ticks[-1]+1, knots=ticks)


def rebuild(job, values, gains=None, timing=None):
    profile = describe(job)
    layout = edit_timing(profile, timing)
    original = np.asarray(profile["values"])
    edited = np.asarray(values, dtype=float)
    if edited.shape != (len(layout["ticks"]), 6) or not np.isfinite(edited).all():
        raise ValueError("Provide six finite target forces at every control point.")
    if edited.min() < profile["floor"] or edited.max() > profile["peak"]:
        raise ValueError("Tendon target outside force limits.")
    k = profile["release"]
    r = layout["release"]
    if (np.any(edited[layout["locked"]] != original[profile["locked"]]) or
            not np.allclose(edited[r]-edited[r-1], original[k]-original[k-1], atol=1e-8, rtol=0)):
        raise ValueError("Keep preload fixed and hold targets linked.")
    # The editor sends final knot values. Scale the original in-between
    # samples too, then add only the remaining point and preload corrections.
    gain = np.ones(6) if gains is None else np.asarray(gains, dtype=float)
    if gain.shape != (6,) or not np.isfinite(gain).all() or (gain < 0).any():
        raise ValueError("Provide a finite nonnegative gain for each tendon.")
    table = np.array(job["targets"], dtype=float)
    ticks = layout["ticks"]
    if ticks != profile["ticks"]:
        # Preserve recorded in-between samples on untouched intervals.
        # Rebuild changed intervals as linear ramps between the new handles.
        old = profile["ticks"]
        shifted = {t: j for j, t in enumerate(old[:k-1]) if t < ticks[r-1]}
        shifted[ticks[r-1]] = k-1
        shifted.update({old[j]+ticks[r]-old[k]: j for j in range(k, len(old))})
        revised = np.empty((ticks[-1]+1, 6))
        for index, (a, b) in enumerate(zip(ticks, ticks[1:])):
            j = shifted.get(a)
            if j is not None and shifted.get(b) == j+1 and old[j+1]-old[j] == b-a:
                segment = table[old[j]:old[j+1]+1] * gain
                revised[a:b+1] = segment + np.linspace(
                    edited[index]-segment[0], edited[index+1]-segment[-1], b-a+1)
            else:
                revised[a:b+1] = np.linspace(edited[index], edited[index+1], b-a+1)
        table = revised
    else:
        table *= gain
        correction = edited - original * gain
        for i in range(6):
            table[:, i] += np.interp(np.arange(len(table)), ticks, correction[:, i])
    table[ticks] = edited
    if not np.isfinite(table).all():
        raise ValueError("Provide finite tendon targets.")
    # Interpolated edits on millikgf-rounded samples can dip just below zero.
    # Keep larger violations visible to the trajectory validator.
    table[(table < 0) & (table >= -0.001 - 1e-12)] = 0.0
    return table


def apply_targets(job, table, layout=None):
    """Keep the original prediction as a reference for the edited commands."""
    revised = deepcopy(job)
    revised.setdefault("original_targets", job["targets"])
    revised.update(session=str(uuid4()), targets=table.tolist())
    revised["trials"][0].update(uuid=str(uuid4()), edited_from=job["session"],
                                profile_edited=True)
    if layout is not None:
        tr = revised["trials"][0]
        tr.update(phases(layout))
        if tr.get("prepare_ticks"):
            tr["knots"] = tr["knots"][3:]
    return revised
