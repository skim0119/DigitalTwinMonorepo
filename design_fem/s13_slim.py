"""Reduce the outside of the S13P guide drums between their cone stops."""

import sys
import numpy as np
import gmsh as gm
from direct_stack import OUT, occ, taper, guide
from direct_check import export, verify_body
from s13_print import PARTS, NAME as STOCK, SEAL, GUIDE_EXTRA, EDGES
from spiral_stack import profile, FULL_BASE
from spiral_check import check, probe_step
from flange_check import bounds

if FULL_BASE:
    raise ValueError("Use s13_print.py --full-base for the standard S13P drums")

NAME = "SpiRob-S13P-slim"
FOLDER = OUT.parent / "s13p-slim"
FOLDER.mkdir(exist_ok=True)


def band(c):
    """Tangent ends of the exposed cylindrical band, in axial mm."""
    i = c.number
    a = EDGES[i - 1]
    b = EDGES[i]
    lo = a + profile(a, 1)[1][-1, 1] if i > 1 else c.station - c.half
    hi = b - profile(b, -1)[1][-1, 1] if i < len(PARTS) else c.station + c.half
    return lo, hi


def recess(c):
    """Closed cutter meridian. Round the four transitions into the waist."""
    a, b = band(c)
    land = max(1.55, 0.125 * (b - a))
    proximal, distal = a + land, b - land
    waist = c.cavity + SEAL
    points = np.array([[z, taper(z, PARTS)] for z in (a, proximal, distal, b)])
    u, v = points[1:3, 1]
    left = proximal + 0.56 * (u - waist)
    right = distal - 0.56 * (v - waist)
    assert right - left > 1
    assert np.subtract(*guide(right)) - GUIDE_EXTRA > waist
    pts = np.insert(points, 2, [[left, waist], [right, waist]], axis=0)
    curve = []
    for i in range(1, 5):
        x, y, z = pts[i - 1 : i + 2]
        p = (x - y) / np.linalg.norm(x - y)
        q = (z - y) / np.linalg.norm(z - y)
        h = np.arccos(p @ q) / 2
        fillet = 0.44
        # The arc at the lip and at the root stays inside the original taper.
        offset = fillet / np.tan(h)
        mid = (p + q) / np.linalg.norm(p + q)
        curve.extend(
            [y + offset * p, y + mid * fillet * (1 / np.sin(h) - 1), y + offset * q]
        )
    # Start/end at the tangent points on the original surface.
    return np.vstack([curve, [curve[-1][0], u + 1.5], [curve[0][0], u + 1.5], curve[0]])


def cutter(c):
    xyz = [occ.addPoint(r, 0, z) for z, r in recess(c)]
    wire = []
    i = 0
    while i < len(xyz) - 1:
        if i in (0, 3, 6, 9):
            wire.append(occ.addCircleArc(*xyz[i : i + 3], center=False))
            i += 2
        else:
            wire.append(occ.addLine(xyz[i], xyz[i + 1]))
            i += 1
    face = occ.addPlaneSurface([occ.addWire(wire, checkClosed=True)])
    return next(
        t for t in occ.revolve([(2, face)], 0, 0, 0, 0, 0, 1, 2 * np.pi) if t[0] == 3
    )


def build(cells, suffix):
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    name = NAME + suffix
    try:
        (body,) = occ.importShapes(str(OUT / (STOCK + suffix + ".step")))
        before = occ.getMass(*body)
        reliefs = [cutter(c) for c in cells if c.number != len(PARTS)]
        (solid,) = occ.cut([body], reliefs)[0]
        occ.synchronize()
        assert solid[0] == 3
        assert not gm.model.getBoundary(gm.model.getBoundary([solid]))
        print(name, before, occ.getMass(*solid), flush=True)
        gm.write(str(OUT / (name + ".step")))
    finally:
        gm.finalize()
    export(name, mesh_max=0.68, mesh_min=0.11, curvature=32)
    verify_body(name, cells, guide_sets=len(cells) + len(reliefs))
    if not suffix:
        probe_step(name, GUIDE_EXTRA)
        print("Stop checks", check(cells, GUIDE_EXTRA)[:, 4:].min(0))
        print("Non-neighbor lower bound", bounds(cells, EDGES)[:, 2].min())


if __name__ == "__main__":
    four = "--first-four" in sys.argv
    cells, suffix = (PARTS[:4], "-1-4") if four else (PARTS, "")
    folder = FOLDER / ("first-four" if four else "arm")
    if "--plate" in sys.argv:
        from s13_plate import pack

        pack(
            folder,
            cells,
            NAME + suffix,
            guide_sets=sum(1 + (c.number < len(PARTS)) for c in cells),
        )
    elif "--slice" in sys.argv:
        from s13_plate import slice_plate

        slice_plate(folder, NAME + suffix)
    elif "--audit" in sys.argv:
        from s13_audit import audit

        audit(folder, cells)
    else:
        build(cells, suffix)
