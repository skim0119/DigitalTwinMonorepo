"""Generate a routed STEP assembly and test the D20 surface mesh."""

import sys
import numpy as np
import gmsh as gm
import trimesh as tm
from direct_stack import CELLS, OUT, ANGLE, LENGTH, guide, taper

TAPER = "--taper" in sys.argv
NAME = "SpiRob-D20T" if TAPER else "SpiRob-D20"
CORD = 0.39


def export(name=NAME, *, mesh_max=0.58, mesh_min=0.06, curvature=42):
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    occ = gm.model.occ
    body = occ.importShapes(str(OUT / (name + ".step")))
    occ.synchronize()
    for key, val in dict(
        MeshSizeMax=mesh_max,
        MeshSizeFromCurvature=curvature,
        MeshSizeMin=mesh_min,
        MeshSizeExtendFromBoundary=0,
        Algorithm=6,
        MaxNumThreads2D=4,
    ).items():
        gm.option.setNumber("Mesh." + key, val)
    gm.model.mesh.generate(2)
    f = OUT / (name + ".stl")
    gm.write(str(f))
    m = tm.load(f)
    assert abs(m.volume / occ.getMass(*body[0]) - 1) < 0.005
    m.export(f)
    gm.finalize()


def route(name=NAME):
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    occ = gm.model.occ
    occ.importShapes(str(OUT / (name + ".step")))
    for a in np.arange(6) * np.pi / 3:
        direction = np.array([np.cos(a), np.sin(a)])
        start = -5
        xy = guide(start)[0] * direction
        dz = LENGTH - start
        dxy = guide(LENGTH)[0] * direction - xy
        occ.addCylinder(*xy, start, *dxy, dz, CORD)
    occ.synchronize()
    routed = str(OUT / (name + "-routed.step"))
    gm.write(routed)
    gm.clear()
    gm.model.add("verify")
    assert len(occ.importShapes(routed)) == 7
    gm.finalize()


def clearance(tri, xy, slope):
    # Orthographic projection onto a plane normal to the cable, followed by
    # minimum point-to-triangle distance in that plane.
    a = np.r_[slope, 1.0]
    a /= np.linalg.norm(a)
    b = np.cross(a, [0, 1, 0])
    b /= np.linalg.norm(b)
    v = (tri - np.r_[xy, 0.0]) @ np.array([b, np.cross(a, b)]).T
    v = v[np.all((v.min(axis=1) < 1.5) & (v.max(axis=1) > -1.5), axis=1)]
    dv = np.roll(v, -1, axis=1) - v
    cross = v[:, :, 0] * dv[:, :, 1] - v[:, :, 1] * dv[:, :, 0]
    if ((cross.min(1) > 1e-12) | (cross.max(1) < -1e-12)).any():
        return 0
    t = np.clip(-(dv * v).sum(2) / np.maximum((dv * dv).sum(2), 1e-18), 0, 1)
    return np.linalg.norm(v + t[:, :, None] * dv, axis=2).min()


def verify_body(name, cells, *, guide_sets=None, guide=guide):
    mesh = tm.load(OUT / (name + ".stl"))
    assert mesh.is_volume and mesh.body_count == 1
    assert mesh.euler_number == 2 - 2 * 6 * (
        len(cells) if guide_sets is None else guide_sets
    )
    tri = mesh.triangles
    gaps = []
    for a in np.arange(6) * np.pi / 3:
        unit = np.array([np.cos(a), np.sin(a)])
        slope = (guide(LENGTH)[0] - guide(0)[0]) / LENGTH
        gaps.append(clearance(tri, guide(0)[0] * unit, slope * unit) - CORD)
    assert min(gaps) > 0
    # The tip seal is the only material crossing the axial line.
    before = tri[tri[:, :, 2].min(1) < cells[-1].station]
    bore = clearance(before, np.zeros(2), np.zeros(2))
    assert bore > 0.6
    print("Volume mm^3", mesh.volume, "Euler", mesh.euler_number)
    print("Six radial cord clearances mm", np.round(gaps, 4))
    print("Airway radial clearance mm", bore)


def verify():
    verify_body(NAME, CELLS)
    # Each pair is hinged at the neck, with the rim planes tilted equally
    # about the bisector. Positive support-plane separation rules out rim contact.
    bend = []
    for a, b in zip(CELLS, CELLS[1:]):
        pitch = b.station - a.station
        assert abs(b.radius / a.radius - np.exp(-0.1 * ANGLE)) < 2e-6
        bend.append(
            (pitch - a.half - b.half) * np.cos(ANGLE / 2)
            - (
                (taper(a.station + a.half) + taper(b.station - b.half))
                if TAPER
                else (a.radius + b.radius)
            )
            * np.sin(ANGLE / 2)
        )
    assert min(bend) > 0
    print("Minimum 30 degree rim gap mm", min(bend))
    print(
        "Outer ligament mm",
        min(
            (taper(z) if TAPER else c.radius) - sum(guide(z))
            for c in CELLS
            for z in (c.station - c.half, c.station + c.half)
        ),
    )
    print(
        "Air-side ligament mm",
        min(np.subtract(*guide(c.station + c.half)) - c.cavity for c in CELLS),
    )


if __name__ == "__main__":
    if "--verify-only" not in sys.argv:
        export()
        route()
    verify()
