"""Verify D13C stop geometry at the guide azimuth, the narrowest contact line."""

import numpy as np
from cone_stack import DRUMS, EDGES, HALF, NAME, ROUND, T, opening, profile, root
from direct_check import CORD
from direct_stack import ANGLE, OUT, guide, taper
from flange_check import bounds, fold_support


def contact(p):
    """Common radial range on the uninterrupted cone outside all guide holes."""
    lo = max(opening(p, side, 1) for side in (-1, 1))
    hi = min(profile(p, side)[1][0, 0] for side in (-1, 1))
    return np.array([lo, hi])


def check():
    checks = []
    for a, b, p in zip(DRUMS, DRUMS[1:], EDGES[1:-1]):
        shoulder = root(p)
        assert np.allclose(
            [p - a.station - a.half, b.station - b.half - p], shoulder * T
        )
        for side, c in zip((-1, 1), (a, b)):
            center, arc = profile(p, side)
            assert c.cavity < shoulder < opening(p, side, -1)
            assert np.allclose(np.linalg.norm(arc - center, axis=1), ROUND)
            assert np.all(arc[:, 1] >= arc[:, 0] * T - 1e-9)
            assert np.isclose(arc[-1, 0], taper(p + side * arc[-1, 1], DRUMS))
        # Prior to closure each cone lies strictly on its own side of the
        # bisector since r*(tan(15 deg)-tan(bend/2)) is positive.
        r = contact(p)
        assert r[1] > r[0]
        assert np.allclose(r * (-T + 1j), np.exp(1j * ANGLE) * r * (T + 1j))
        length = np.diff(r).item() / np.cos(HALF)
        # At closure the two holes share a radial interval along this line.
        inner = max(opening(p, s, -1) for s in (-1, 1))
        outer = min(opening(p, s, 1) for s in (-1, 1))
        center_r = guide(p)[0]
        allowance = min(center_r - inner, outer - center_r) / np.cos(HALF) - CORD
        fold = (shoulder * T - max(fold_support(a), fold_support(b))) * np.cos(HALF)
        assert fold > 0 and allowance > 0
        checks.append([a.number, b.number, p, shoulder, *r, length, allowance, fold])
    return np.array(checks)


if __name__ == "__main__":
    pairs = bounds(DRUMS, EDGES)
    assert len(pairs) == 66 and pairs[:, 2].min() > 0
    rows = check()
    np.savetxt(
        OUT / f"{NAME}-stops.csv",
        rows,
        delimiter=",",
        fmt="%.8f",
        comments="",
        header="first,second,pivot_mm,root_r_mm,start_r_mm,end_r_mm,outer_contact_length_mm,guide_section_allowance_mm,fold_to_bisector_mm",
    )
    print("Nonadjacent bound", pairs[:, 2].min())
    print(
        "Contact length, guide allowance, fold to bisector (mm)",
        rows[:, -3:].min(axis=0),
        rows[:, -3:].max(axis=0),
    )
