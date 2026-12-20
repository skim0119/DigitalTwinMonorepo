"""Matched 15-degree conical stops with tangent outer blends on the D13 arm."""

import numpy as np
from direct_stack import ANGLE, build, cap, chamber, guide, loft, occ, ring, taper
from direct_check import export, route, verify_body
from flange_stack import DRUMS as FLAT, EDGES, START, END, BASE, TIP

NAME = "SpiRob-D13C"
HALF = ANGLE / 2
T = np.tan(HALF)
ROUND = 0.35
SLOPE = (TIP - BASE) / (END - START)


def root(p):
    return np.subtract(*guide(p)) - 0.32


def opening(p, side, edge=0, tangent=T, *, guide=guide):
    """Radius where a guide center or its +/- radial boundary cuts the cone."""
    g, d = guide(p)
    g1, d1 = guide(p + 1)
    return (g + edge * d) / (1 - side * tangent * ((g1 - g) + edge * (d1 - d)))


def layout():
    d = T * root(EDGES[1:-1])
    lo = np.r_[START, EDGES[1:-1] + d]
    hi = np.r_[EDGES[1:-1] - d, END]
    cells = []
    for c, a, b in zip(FLAT, lo, hi):
        cell = chamber(c.number, (a + b) / 2, c.radius, (b - a) / 2)
        # Keep the two largest corrugations behind the stop bisector.
        if c.number <= 2:
            cell.arch *= 0.9
            cell.wave *= 0.9
        cells.append(cell)
    return cells


DRUMS = layout()


def profile(p, side, angle=HALF, cells=DRUMS, *, taper_slope=SLOPE):
    """Meridian (radius, distance into drum). side = +1 on the tip side."""
    slope = np.tan(angle)
    radius = taper(p, cells) / (1 - side * taper_slope * slope)
    vertex = radius * np.array([1, slope])
    wall = np.arctan2(1, side * taper_slope)
    tangent = ROUND * np.tan((wall - angle) / 2)
    first = vertex - tangent * np.array([np.cos(angle), np.sin(angle)])
    center = first + ROUND * np.array([-np.sin(angle), np.cos(angle)])
    theta = np.linspace(angle, wall, 33)
    arc = center + ROUND * np.c_[np.sin(theta), -np.cos(theta)]
    return center, arc


def conical_rim(c, sign, z, outer, faces):
    j = c.number if sign > 0 else c.number - 1
    if j == 0 or j == len(DRUMS):
        rim = ring(taper(z, DRUMS), z)
        faces.append(cap(rim, outer))
        return rim
    p = EDGES[j]
    center, arc = profile(p, -sign)
    shoulder = ring(root(p), z)
    faces.append(cap(shoulder, outer))
    return rounded_cone(p, -sign, shoulder, center, arc, faces)


def rounded_cone(p, side, shoulder, center, arc, faces):
    start = ring(arc[0, 0], p + side * arc[0, 1])
    rim = ring(arc[-1, 0], p + side * arc[-1, 1])

    def point(v):
        return occ.addPoint(v[0], 0, p + side * v[1])

    curve = occ.addCircleArc(point(arc[0]), point(center), point(arc[-1]))
    (fillet,) = [
        tag
        for dim, tag in occ.revolve([(1, curve)], 0, 0, 0, 0, 0, 1, 2 * np.pi)
        if dim == 2
    ]
    faces.extend([loft(shoulder, start), fillet])
    return rim


if __name__ == "__main__":
    build(DRUMS, NAME, True, EDGES[1:-1], conical_rim)
    route(NAME)
    export(NAME)
    verify_body(NAME, DRUMS)
