"""Post-recording gap labels. Never modify, fill or discard recorded poses."""

import numpy as np

MATCH_MS = 25
RULES = dict(match_ms=MATCH_MS, fixable_span_ms=100, uncertain_span_ms=300,
             max_displacement_mm=6, max_rotation_deg=15, quaternion_tolerance=.02)


def classify(span_ms, before, after):
    if span_ms > RULES["uncertain_span_ms"]:
        return "lost"
    if span_ms <= RULES["fixable_span_ms"]:
        displacement = np.linalg.norm(after[:3] - before[:3]) * 1000
        a, b = before[3:], after[3:]
        cosine = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        if (displacement <= RULES["max_displacement_mm"]
                and cosine >= np.cos(np.deg2rad(RULES["max_rotation_deg"] / 2))):
            return "fixable"
    return "uncertain"


def summarize(names, times, poses, origin):
    """Use actual elapsed time between flanking observations, even for irregular streams."""
    valid = np.isfinite(poses).all(axis=2)
    valid &= abs(np.linalg.norm(poses[:, :, 3:], axis=2) - 1) <= RULES["quaternion_tolerance"]
    bodies = {}
    for j, name in enumerate(names):
        missing = ~valid[:, j]
        count = int(missing.sum())
        gaps = []
        edges = np.flatnonzero(np.diff(np.r_[False, missing, False]))
        for start, stop in edges.reshape(-1, 2):
            label = "lost"
            if start > 0 and stop < len(times):
                span_ms = (times[stop] - times[start-1]) / 1e6
                label = classify(span_ms, poses[start-1, j], poses[stop, j])
            gaps.append(dict(label=label, first=int(start), last=int(stop-1),
                             start_s=float((times[start]-origin) / 1e9),
                             last_s=float((times[stop-1]-origin) / 1e9)))
        bodies[name] = dict(missing=count, percent=100 * count / len(times) if len(times) else None,
                            intervals=gaps)
    return dict(frames=len(times), bodies=bodies)


def report(names, commands, aligned, stamps, raw):
    """Both streams use the first issued profile command as time zero."""
    origin = int(commands[0]) if len(commands) else None
    active = ((stamps >= origin) & (stamps <= commands[-1]) if origin is not None
              else np.zeros(len(stamps), dtype=bool))
    return dict(origin_monotonic_ns=origin, rules=RULES,
                aligned=summarize(names, commands, aligned, origin),
                mocap=summarize(names, stamps[active], raw[active], origin))
