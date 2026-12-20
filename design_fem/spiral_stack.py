"""Unfold 13 spiral chords with an optional complete first chord."""

import sys
import numpy as np
from cone_stack import opening as cone_opening, profile as cone_profile, rounded_cone
from direct_check import export, route, verify_body
import direct_stack as direct
from direct_stack import ANGLE, build, cap, chamber, occ, ring, taper
from flange_stack import BASE, TIP, START, END as REFERENCE_END

FULL_BASE = "--full-base" in sys.argv
NAME = "SpiRob-S13-full" if FULL_BASE else "SpiRob-S13"
COUNT = 13
Q = (TIP / BASE) ** (1 / (COUNT - 1))
# Central spiral vertices and unit chord directions in the curl plane.
VERTICES = (Q * np.exp(1j * ANGLE)) ** np.arange(COUNT + 1)
chords = np.abs(np.diff(VERTICES))
VERTICES *= (REFERENCE_END - START) / (chords.sum() - (chords[0] + chords[-1]) / 2)
DIRECTION = np.diff(VERTICES) / np.abs(np.diff(VERTICES))
MID = (VERTICES[:-1] + VERTICES[1:]) / 2
LENGTHS = np.abs(np.diff(VERTICES))
LENGTHS[-1] *= 0.5
# The inlet face is the first vertex for the complete link. START is
# still the first drum face, inset for the diaphragm and its inlet hub.
if not FULL_BASE:
    LENGTHS[0] *= 0.5
ORIGIN = 0.0 if FULL_BASE else START
END = ORIGIN + LENGTHS.sum() if FULL_BASE else REFERENCE_END
LENGTH = direct.LENGTH + (END - REFERENCE_END)
EDGES = np.r_[0.0, ORIGIN + np.cumsum(LENGTHS)[:-1], LENGTH]
SLOPE = (TIP - BASE) / (END - START)
SCALE = LENGTH / direct.LENGTH


def guide(z):
    return direct.guide(z / SCALE)


def airway(z):
    return direct.airway(z / SCALE)


# The inward ray points from the pivot toward the spiral pole. Project it
# into each link's axial and transverse frame to obtain its two end angles.
rays = -VERTICES / abs(VERTICES)
PROXIMAL = np.angle(1j / (rays[0] / DIRECTION[0]))
DISTAL = np.angle((rays[1] / DIRECTION[0]) / 1j)


def angle(side):
    return PROXIMAL if side > 0 else DISTAL


def opening(p, side, edge=0):
    return cone_opening(p, side, edge, np.tan(angle(side)), guide=guide)


def guide_overlap(p):
    # A radius on a cone projects onto the joint ray by sec(face angle).
    def limits(side):
        return np.array([opening(p, side, k) for k in (-1, 1)]) / np.cos(angle(side))

    u, v = limits(-1), limits(1)
    return np.maximum(u[0], v[0]), np.minimum(u[1], v[1])


def root(p, side):
    return opening(p, side, -1) - 0.24


def layout():
    pivots = EDGES[1:-1]
    lo = np.r_[START, pivots + root(pivots, 1) * np.tan(PROXIMAL)]
    # Set the shallow end back from its stop to clear the wavy diaphragm.
    recess = 0.30 + 0.75 * np.clip((root(pivots, -1) - 7) / 6, 0, 1)
    hi = np.r_[pivots - root(pivots, -1) * np.tan(DISTAL) - recess, END]
    radii = BASE * abs(MID / MID[0])
    return [
        chamber(i, (u + v) / 2, r, (v - u) / 2, guide=guide, airway=airway)
        for i, (u, v, r) in enumerate(zip(lo, hi, radii), 1)
    ]


DRUMS = layout()


def profile(p, side):
    return cone_profile(p, side, angle(side), DRUMS, taper_slope=SLOPE)


def relief(c, p):
    """Cubic shoulder tangent to the diaphragm land and shallow cone."""
    outer = root(p, -1)
    inner = c.cavity + 0.12
    width = outer - inner
    assert width > 0.25
    depth = p - c.station - c.half
    t = np.tan(DISTAL)
    return np.array(
        [
            [inner, depth],
            [inner + 0.4 * width, depth],
            [outer - 0.4 * width, (outer - 0.4 * width) * t],
            [outer, outer * t],
        ]
    )


def rim(c, sign, z, outer, faces):
    j = c.number if sign > 0 else c.number - 1
    if j in (0, COUNT):
        edge = ring(taper(z, DRUMS), z)
        faces.append(cap(edge, outer))
        return edge
    p = EDGES[j]
    side = -sign
    center, arc = profile(p, side)
    r = root(p, side)
    edge = ring(r, p + side * r * np.tan(angle(side)))
    if side > 0:
        faces.append(cap(edge, outer))
    else:
        controls = relief(c, p)
        faces.append(cap(ring(controls[0, 0], z), outer))
        curve = occ.addBezier([occ.addPoint(x, 0, p - y) for x, y in controls])
        faces.extend(
            tag
            for dim, tag in occ.revolve([(1, curve)], 0, 0, 0, 0, 0, 1, 2 * np.pi)
            if dim == 2
        )
    return rounded_cone(p, side, edge, center, arc, faces)


if __name__ == "__main__":
    build(DRUMS, NAME, True, EDGES[1:-1], rim, end_z=LENGTH, guide=guide, airway=airway)
    if not FULL_BASE and "--routed" in sys.argv:
        route(NAME)
    export(NAME)
    verify_body(NAME, DRUMS, guide=guide)
