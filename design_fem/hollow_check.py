"""Geometry and uniform planar curl checks of the hollowed legacy links."""

import numpy as np
import shapely as sh
from shapely.affinity import affine_transform
import trimesh as tm
from hollow20 import BODIES, EDGES, PARTS, ROOT, NAME, OUT, cone_z, GUIDE_EXTRA, airway
from s13_print import dimensions


def pose(turn):
    axis = np.exp(1j * np.deg2rad(turn) * np.arange(len(PARTS)))
    pivots = np.r_[0, np.cumsum(axis * np.diff(EDGES))]
    return axis, pivots


def envelopes(turn):
    # Projection normal to the bending plane. Each original drum is a
    # solid of revolution bounded by its two cones and cylindrical band.
    axis, pivots = pose(turn)
    bodies = np.array(BODIES)
    z = bodies[:, :, 0] - EDGES[:-1, None]
    r = bodies[:, :, 1]
    path = pivots[:-1, None] + axis[:, None] * np.c_[z + 1j * r, (z - 1j * r)[:, ::-1]]
    return sh.polygons(np.stack([path.real, path.imag], axis=2))


def interference(turn):
    shapes = envelopes(turn)
    i, j = np.triu_indices(len(PARTS), 2)
    hit = sh.intersects(shapes[i], shapes[j])
    return np.c_[i[hit] + 1, j[hit] + 1]


def first_overlap():
    for angle in np.arange(0.1, 30.01, 0.1):
        if len(interference(angle)):
            lo, hi = angle - 0.1, angle
            for _ in range(20):
                mid = (lo + hi) / 2
                if len(interference(mid)):
                    hi = mid
                else:
                    lo = mid
            return hi, interference(hi)
    raise ValueError("No interference found through 30 degrees")


def section_overlaps():
    """Confirm overlap in material, excluding voids, in a plane through two guides."""
    mesh = tm.load(OUT / (NAME + ".stl"))
    cut = mesh.section([0, 1, 0], [0, 0, 0])
    plastic = sh.union_all([sh.Polygon(v[:, [2, 0]]) for v in cut.discrete])
    pieces = [
        plastic.intersection(sh.box(a[0], -20, d[0], 20)) for a, _, _, d in BODIES
    ]
    axis, pivots = pose(30)
    moved = []
    for i, part in enumerate(pieces):
        u, v = axis[i].real, axis[i].imag
        shift = pivots[i] - axis[i] * EDGES[i]
        moved.append(affine_transform(part, [u, -v, v, u, shift.real, shift.imag]))
    rows = [
        (i, j, moved[i - 1].intersection(moved[j - 1]).area)
        for i, j in interference(30)
    ]
    np.savetxt(
        ROOT / "overlap.csv",
        rows,
        delimiter=",",
        header="link_a,link_b,section_overlap_mm2",
        fmt="%.8g",
        comments="",
    )
    return rows


def inspect():
    survey = dimensions(PARTS, GUIDE_EXTRA)
    t = np.linspace(0, 1, 301)[:, None]
    theta = np.linspace(0, np.pi / 2, 145)
    rows = []
    for part, (a, b, c, d), values in zip(PARTS, BODIES, survey):
        x = part.surface(-1, True, t, theta)
        y = part.surface(1, True, t, theta)
        r = np.hypot(x[:, :, 0], x[:, :, 1])
        inset = min(
            (x[:, :, 2] - cone_z(a, b, r)).min(), (cone_z(c, d, r) - y[:, :, 2]).min()
        )
        assert min(inset, values[-1], part.cavity - part.hub) > 0
        assert values[1] > 1.10 and values[-2] >= 1.18
        if part.number > 1:
            assert abs(cone_z(a, b, 0) - EDGES[part.number - 1]) < 0.0001
        rows.append(
            [
                part.number,
                part.station,
                part.cavity - part.hub,
                values[1],
                values[-2],
                values[-1],
                inset,
                a[1] - airway(a[0]),
            ]
        )
    rows = np.asarray(rows)
    print("Minimum dimensions", rows.min(0))
    np.savetxt(
        ROOT / "links.csv",
        rows,
        delimiter=",",
        fmt="%.8g",
        comments="",
        header="link,center_mm,free_span_mm,sampled_wall_mm,guide_ligament_mm,opposed_gap_mm,face_recess_mm,proximal_neck_wall_mm",
    )
    angle, pairs = first_overlap()
    print("Uniform curl envelope overlap", angle, pairs)
    print("At 30 deg, section overlap in mm²", section_overlaps())
    assert not len(interference(22))
    return rows


if __name__ == "__main__":
    inspect()
