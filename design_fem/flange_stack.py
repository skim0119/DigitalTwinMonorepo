"""Direct stack with hinge spacing set by the closing angle of adjacent flanges."""

from dataclasses import asdict
import csv

import numpy as np

from direct_check import export, route, verify_body
from direct_stack import ANGLE, CELLS, LENGTH, OUT, build, chamber, guide, taper

NAME = "SpiRob-D13"
BASE, TIP = CELLS[0].radius, CELLS[-1].radius
START, END = 2.5, LENGTH - 1.25


def layout(count=13, ratio=0.90):
    # Similar chords at equal turns give a discrete logarithmic spiral.
    radii = np.geomspace(BASE, TIP, count)
    chords = ratio ** np.arange(count)
    edges = np.r_[0.0, np.cumsum(LENGTH * chords / chords.sum())]
    pivots = edges[1:-1]
    # Place both faces d from each pivot. At the stop, the smaller corner
    # lands on the larger flat annulus. Solve d = R(pivot + d) tan(angle/2).
    slope = (TIP - BASE) / (END - START)
    d = (BASE + slope * (pivots - START)) / (1 / np.tan(ANGLE / 2) - slope)
    lo = np.r_[START, pivots + d]
    hi = np.r_[pivots - d, END]
    cells = [
        chamber(i, (a + b) / 2, r, (b - a) / 2)
        for i, (a, b, r) in enumerate(zip(lo, hi, radii), 1)
    ]
    return cells, edges


DRUMS, EDGES = layout()


def report():
    with (OUT / f"{NAME}.csv").open("w") as f:
        rows = []
        for c, a, b in zip(DRUMS, EDGES, EDGES[1:]):
            u, v = c.station - c.half, c.station + c.half
            rows.append(
                dict(
                    **asdict(c),
                    start=a,
                    end=b,
                    proximal=u,
                    distal=v,
                    proximal_radius=taper(u, DRUMS),
                    distal_radius=taper(v, DRUMS),
                )
            )
            assert min(taper(z, DRUMS) - sum(guide(z)) for z in (u, v)) > 0.8
            assert np.subtract(*guide(v)) - c.cavity >= 0.7999
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for group in (CELLS, DRUMS):
        print(len(group), "drums cover", sum(2 * c.half for c in group) / LENGTH)


if __name__ == "__main__":
    report()
    build(DRUMS, NAME, True, EDGES[1:-1])
    route(NAME)
    export(NAME)
    verify_body(NAME, DRUMS)
