"""Check the S13 rays, conical stops, bores, folds and inter-turn gaps."""

import gmsh as gm
import numpy as np
from direct_check import CORD
from direct_stack import ANGLE, OUT, taper
from flange_check import bounds, fold_support
from spiral_stack import (
    COUNT,
    FULL_BASE,
    LENGTH,
    guide,
    BASE,
    TIP,
    Q,
    DIRECTION,
    DISTAL,
    DRUMS,
    EDGES,
    END,
    LENGTHS,
    MID,
    NAME,
    PROXIMAL,
    START,
    VERTICES,
    angle,
    guide_overlap,
    opening,
    profile,
    relief,
    root,
)


def contact(p, extra=0.0):
    """Unbroken part outside both guide openings, measured on the common ray."""
    g, r = guide(p)
    lo = max(
        opening(p, s, 1) * (1 + extra / (g + r)) / np.cos(angle(s)) for s in (-1, 1)
    )
    hi = min(profile(p, s)[1][0, 0] / np.cos(angle(s)) for s in (-1, 1))
    return np.array([lo, hi])


def check(cells=DRUMS, extra=0.0):
    assert np.isclose(PROXIMAL + DISTAL, ANGLE)
    # Independently rebuild the curl by hinge rotations of the straight arm.
    directions = np.exp(1j * ANGLE * np.arange(COUNT))
    start = VERTICES[0] if FULL_BASE else MID[0]
    rebuilt = start + DIRECTION[0] * np.cumsum(directions * LENGTHS)
    assert np.allclose(rebuilt, np.r_[VERTICES[1:-1], MID[-1]])
    assert np.allclose(taper(np.array([START, END]), cells), [BASE, TIP])
    if FULL_BASE:
        assert np.allclose(np.diff(EDGES)[1:-1], Q * np.diff(EDGES)[:-2])
    else:
        midpoints = np.r_[START, (EDGES[1:-2] + EDGES[2:-1]) / 2, END]
        assert np.allclose(taper(midpoints, DRUMS), [c.radius for c in DRUMS])
    result = []
    for j, (a, b, p) in enumerate(zip(cells, cells[1:], EDGES[1:-1]), 1):
        ray = -VERTICES[j] / abs(VERTICES[j])
        for s, c, axis in [(-1, a, DIRECTION[j - 1]), (1, b, DIRECTION[j])]:
            face = angle(s)
            assert np.isclose(axis * (s * np.sin(face) + 1j * np.cos(face)), ray)
            assert c.cavity < root(p, s) < opening(p, s, -1)
            _, arc = profile(p, s)
            assert np.all(arc[:, 1] >= np.tan(face) * arc[:, 0] - 1e-9)
            assert np.isclose(arc[-1, 0], taper(p + s * arc[-1, 1], DRUMS))
        # The cubic blend stays behind the stop if all control points do.
        u = relief(a, p)
        assert np.all(u[:, 1] >= np.tan(DISTAL) * u[:, 0] - 1e-9)
        lo, hi = guide_overlap(p)
        allowance = (hi - lo) / 2 - CORD
        lo, hi = contact(p, extra)
        extent = hi - lo
        fold = min(
            (p - a.station - a.half - fold_support(a, DISTAL, EDGES)) * np.cos(DISTAL),
            (b.station - b.half - p - fold_support(b, PROXIMAL, EDGES))
            * np.cos(PROXIMAL),
        )
        assert min(allowance, extent, fold) > 0
        result.append(
            [j, p, VERTICES[j].real, VERTICES[j].imag, extent, allowance, fold]
        )
    return np.array(result)


def probe_step(name=NAME, extra=0.0):
    """Check the exported boundary on each side of every predicted stop."""
    gm.initialize()
    try:
        gm.option.setNumber("General.Terminal", 0)
        (solid,) = gm.model.occ.importShapes(str(OUT / (name + ".step")))
        gm.model.occ.synchronize()
        assert solid[0] == 3
        for p in EDGES[1:-1]:
            for side in (-1, 1):
                a = angle(side)
                for d in np.linspace(*contact(p, extra), 5)[1:-1]:
                    for delta in (-0.01, 0.01):
                        xyz = [d * np.cos(a), 0, p + side * (d * np.sin(a) + delta)]
                        assert gm.model.isInside(*solid, xyz) == (delta > 0)
    finally:
        gm.finalize()


if __name__ == "__main__":
    checks = check()
    pairs = bounds(DRUMS, EDGES)
    assert len(pairs) == (COUNT - 1) * (COUNT - 2) // 2 and pairs[:, 2].min() > 0
    print(
        "Contact, section allowance and fold margins",
        checks[:, 4:].min(0),
        checks[:, 4:].max(0),
    )
    print("Nonadjacent", pairs[pairs[:, 2].argmin()])
    print("Length and end radii", LENGTH, taper(np.array([START, END]), DRUMS))
    np.savetxt(
        OUT / f"{NAME}-stops.csv",
        checks,
        delimiter=",",
        fmt="%.9f",
        comments="",
        header="joint,pivot_mm,curl_x_mm,curl_y_mm,contact_length_mm,bore_section_allowance_mm,fold_to_ray_mm",
    )
    probe_step()
    print("Verified STEP contact profiles")
