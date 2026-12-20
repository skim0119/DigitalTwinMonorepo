"""Check planar curl without extension, including unequal joint rotations."""

import numpy as np
from scipy.ndimage import minimum_filter1d

from direct_stack import ANGLE, OUT, guide, taper
from flange_stack import DRUMS, EDGES, NAME


def bounds(cells, edges, n=60):
    """Bound every non-neighbor gap for all same-sense joint angles in [0, ANGLE].

    Enclose each drum in a full pivot-to-pivot frustum. Project the trapezoids
    in the bend plane onto candidate separating axes. In the frame of drum i,
    keep the minimum projected distance to the next pivot for each attainable
    heading, independently per axis. Each transition admits the preceding n+1
    headings. A positive bound for any axis separates the two envelopes.
    """
    lengths = np.diff(edges)
    r = taper(edges, cells)
    delta = ANGLE / n
    axes = np.deg2rad(np.arange(0, 181, 2))[:, None]
    t = delta * np.arange((len(cells) - 1) * n + 1) - axes
    x = np.cos(t)
    y = abs(np.sin(t))
    out = []
    for i in range(len(cells) - 2):
        p = np.full_like(t, np.inf)
        p[:, 0] = np.minimum(lengths[i] * x[:, 0] - r[i] * y[:, 0], -r[i + 1] * y[:, 0])
        for j in range(i + 1, len(cells)):
            p = minimum_filter1d(
                p, size=n + 1, origin=n // 2, axis=1, mode="constant", cval=np.inf
            )
            if j > i + 1:
                gap = p + np.minimum(-r[j] * y, lengths[j] * x - r[j + 1] * y)
                # Rounding absolute headings to nearest grid points preserves
                # the joint bounds since ANGLE is n steps. Each rotated vector
                # moves by at most its length times half a step.
                error = (edges[j + 1] - edges[i + 1] + r[j]) * delta / 2
                out.append([i + 1, j + 1, gap.max(0).min() - error])
            p += lengths[j] * x
    return np.array(out)


def fold_support(c, angle=ANGLE / 2, edges=EDGES):
    """Upper bound on dry-face reach toward the joint bisector, all azimuths."""
    span = c.cavity - c.hub
    t = np.linspace(0, 1, 2001)
    lo, hi = t[:-1], t[1:]
    # Bound trigonometric variation over each interval by its derivative.
    fold = np.minimum(1, np.sin(np.pi * lo) ** 2 + np.pi * (hi - lo))
    sine = np.minimum(1, abs(np.sin(2 * np.pi * lo)) + 2 * np.pi * (hi - lo))
    amp = c.arch + c.wave
    slope = (c.drop + np.pi * amp * sine) / span
    twist = 4 * c.wave * fold / (c.hub + span * lo)
    offset = (
        c.thickness
        / 2
        * (np.sqrt(1 + slope**2 + twist**2) - np.hypot(1, c.drop / span))
    )
    rise = offset - c.drop * (1 - hi) + amp * fold
    assert rise.max() < min(
        c.station - c.half - edges[c.number - 1], edges[c.number] - c.station - c.half
    )
    return np.max(rise + (c.hub + span * hi) * np.tan(angle))


def stops():
    result = []
    for a, b, pivot in zip(DRUMS, DRUMS[1:], EDGES[1:-1]):
        u, v = a.station + a.half, b.station - b.half
        d = pivot - u
        r1, r2 = taper(np.array([u, v]), DRUMS)
        # Axial distance of the smaller inside corner from the larger face
        # decreases monotonically through the curl. It reaches zero at 30°.
        stop = 2 * np.arctan2(d, r2)
        assert np.isclose(v - pivot, d) and np.isclose(stop, ANGLE, atol=1e-10, rtol=0)
        land = r2 - sum(guide(u))
        assert land > 0 and r1 > r2
        # Test each folded face against the full opposite drum and membrane.
        # Both projections are largest at the limiting half-angle.
        fa, fb = fold_support(a), fold_support(b)
        t = np.tan(ANGLE / 2)
        gap = (2 * d - max(fa + fb, fa + r2 * t, fb + r1 * t)) * np.cos(ANGLE / 2)
        assert gap > 0
        result.append([a.number, b.number, 2 * d, np.rad2deg(stop), land, gap])
    return np.array(result)


if __name__ == "__main__":
    pairs = bounds(DRUMS, EDGES)
    assert np.all(pairs[:, 2] > 0)
    checks = stops()
    for kind, data, fields in [
        ("gaps", pairs, "first,second,lower_bound_mm"),
        (
            "stops",
            checks,
            "first,second,straight_gap_mm,stop_deg,guide_to_contact_mm,fold_clearance_bound_mm",
        ),
    ]:
        np.savetxt(
            OUT / f"{NAME}-{kind}.csv",
            data,
            delimiter=",",
            header=fields,
            comments="",
            fmt="%.9f",
        )
    print("Closest bound", pairs[pairs[:, 2].argmin()])
    print("Minimum stop checks", checks.min(axis=0))
