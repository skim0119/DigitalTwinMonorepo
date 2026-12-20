"""Prepare the non-axisymmetric S13 base and a standalone Autodesk Fusion script."""

import sys
import json
from pathlib import Path
import numpy as np
import gmsh as gm

from direct_stack import ANGLE, OUT, assemble, cap, occ, ring, taper
from fusion16.profile import GUIDE_Y, GUIDE_OFFSETS, GUIDE_RADII
from spiral_stack import (
    COUNT,
    DRUMS,
    EDGES,
    END,
    START,
    FULL_BASE,
    LENGTH,
    SCALE,
    airway,
    angle,
    profile,
    relief,
    root,
)

SLIM = "--slim" in sys.argv
PRINT = SLIM or FULL_BASE or "--print" in sys.argv
if FULL_BASE and SLIM:
    raise ValueError("The full first link is for the standard S13P drums")
GUIDE_EXTRA = 0.0
if PRINT:
    from s13_print import PARTS as DRUMS, GUIDE_EXTRA, TAG

    if SLIM:
        TAG = "S13P-slim"
else:
    TAG = "S13"
FOLDER = OUT.parent / TAG.lower()
FOLDER.mkdir(exist_ok=True)


def boundary(c, side):
    """(z, radius) at the inner end of each revolved flange."""
    j = c.number - (side == 1)
    if j == 0 or j == COUNT:
        z = START if j == 0 else END
        return z, c.cavity + 0.55
    p = EDGES[j]
    r = root(p, side)
    return p + side * r * np.tan(angle(side)), r


def core_end(c, sign, z, outer, faces):
    """Retain the original membrane, shoulder and relief, stopping at the cones."""
    v, r = boundary(c, -sign)
    edge = ring(r, v)
    if sign < 0 or c.number == COUNT:
        faces.append(cap(edge, outer))
    else:
        p = EDGES[c.number]
        controls = relief(c, p)
        faces.append(cap(ring(controls[0, 0], z), outer))
        curve = occ.addBezier([occ.addPoint(x, 0, p - y) for x, y in controls])
        faces.extend(
            t
            for d, t in occ.revolve([(1, curve)], 0, 0, 0, 0, 0, 1, 2 * np.pi)
            if d == 2
        )
    return edge


def sketch(c):
    def end(side):
        j = c.number - (side == 1)
        z, r = boundary(c, side)
        if j in (0, COUNT):
            return [(z, r), (z, taper(z, DRUMS))]
        arc = profile(EDGES[j], side)[1][[0, 16, 32]]
        return [(z, r)] + [(EDGES[j] + side * d, x) for x, d in arc]

    a, b = end(1), end(-1)
    # Include a narrow overlap inside the base so joining does not depend on
    # the kernel recognizing coincident loft and revolved conical surfaces.
    middle = np.mean([a[0], b[0]], axis=0) - [0, 0.13]
    path = a + b[::-1] + [middle.tolist(), a[0]]
    return dict(
        points=path,
        arcs=([1] if len(a) == 4 else []) + ([len(a)] if len(b) == 4 else []),
    )


def reference():
    """Construction lines in the folded pose, oriented like the straight part."""
    axes = np.exp(1j * ANGLE * np.arange(COUNT))
    nodes = np.r_[0, np.cumsum(axes * np.diff(EDGES))]
    lines = []
    for i, c in enumerate(DRUMS):
        path = sketch(c)["points"][:-2]
        for s in (-1, 1):
            chain = [nodes[i] + axes[i] * (z - EDGES[i] + 1j * r * s) for z, r in path]
            lines.extend(zip(chain, chain[1:]))
        lines.append((nodes[i], nodes[i + 1]))
    return [[(p.real, p.imag) for p in pair] for pair in lines]


def prepare():
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    gm.model.add("S13 membrane core")
    vol = assemble(DRUMS, True, EDGES[1:-1], core_end, end_z=LENGTH, airway=airway)
    print("Core mm3", occ.getMass(3, vol))
    gm.write(str(FOLDER / f"{TAG}-core.step"))
    gm.finalize()
    generate()


def generate():
    spec = dict(
        rims=[sketch(c) for c in DRUMS],
        reference=reference(),
        stations=[0, GUIDE_Y * SCALE],
        offsets=GUIDE_OFFSETS,
        radii=[r + GUIDE_EXTRA for r in GUIDE_RADII],
        length=LENGTH,
        volume=67.42541 if PRINT else 62.10581,
        routed=int(not PRINT and "--routed" in sys.argv),
    )
    if FULL_BASE:
        # Independently integrated volume of the S13P-full STEP in cm³.
        spec["volume"] = 73.13789537
    if SLIM:
        from s13_slim import recess

        spec["volume"] = 39.69724
        spec["waists"] = [
            dict(points=recess(c).tolist(), arcs=[0, 3, 6, 9]) for c in DRUMS[:-1]
        ]
    source = Path(__file__).with_name("s13_native.py").read_text()
    (FOLDER / f"{TAG}.py").write_text(
        source.replace("S13", TAG)
        .replace("SPEC = None", "SPEC = " + json.dumps(spec))
        .replace("DEFAULT_DIR = None", "DEFAULT_DIR = " + repr(str(FOLDER)))
    )


if __name__ == "__main__":
    prepare()
