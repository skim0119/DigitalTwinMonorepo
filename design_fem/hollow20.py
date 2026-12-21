"""Remove two face pockets and a shared air cavity from each original SpiRob link."""

import sys
import gmsh as gm
import numpy as np
from direct_stack import Cell, OUT, occ, skin, cap, ring, loft, guide, airway
from direct_check import export, verify_body
from fusion16.profile import BODIES
from s13_print import GUIDE_EXTRA, WALL, SEAL
from s13_hose import make_barb, BORE, LENGTH as BARB

ROOT = OUT.parent / "hollow20"
ROOT.mkdir(exist_ok=True)
NAME = "SpiRob-H20"
BASE = 3.75
LAND = 0.14


def cone_z(a, b, r):
    return a[0] + (r - a[1]) * (b[0] - a[0]) / (b[1] - a[1])


EDGES = np.r_[0.0, [cone_z(c, d, 0) for _, _, c, d in BODIES[:-1]], BODIES[-1][-1][0]]


def cell(i, body):
    a, b, c, d = body
    # Size the wet pocket from the narrow end of the taper. Keep a collar
    # of original material between the cut and the entire sloping guide.
    cavity = np.subtract(*guide(d[0])) - GUIDE_EXTRA - SEAL
    hub = a[1] + 0.06 + LAND
    span = cavity - hub
    scale = min(span / 8.18, (span / 8.18) ** 2)
    drop = 0.245 * span
    inset = 0.43 + 1.18 * scale
    lo = cone_z(a, b, cavity) + inset
    hi = cone_z(c, d, cavity) - inset
    return Cell(
        i,
        (lo + hi) / 2,
        b[1],
        (hi - lo) / 2,
        hub,
        cavity,
        drop,
        1.33 * scale,
        0.55 * scale,
        WALL,
    )


PARTS = [cell(i, b) for i, b in enumerate(BODIES, 1)]


def blank(count):
    # Original 20-link meridian, down to the last shoulder and neck.
    z = EDGES[count]
    outline = [(0, 0), (0, BASE)]
    for body in BODIES[:count]:
        outline.extend(body)
    if count < len(BODIES):
        d = BODIES[count - 1][-1]
        a = BODIES[count][0]
        outline.append((z, np.interp(z, [d[0], a[0]], [d[1], a[1]])))
    outline.append((z, 0))
    pts = [occ.addPoint(r, 0, z) for z, r in outline]
    edges = [occ.addLine(x, y) for x, y in zip(pts, pts[1:] + pts[:1])]
    f = occ.addPlaneSurface([occ.addWire(edges, checkClosed=True)])
    (solid,) = [
        t for t in occ.revolve([(2, f)], 0, 0, 0, 0, 0, 1, 2 * np.pi) if t[0] == 3
    ]
    return solid


def volume(faces):
    return 3, occ.addVolume([occ.addSurfaceLoop(faces, sewing=True)])


def pockets(c):
    a, _, _, d = BODIES[c.number - 1]
    dry_tools = []
    wet_faces = []
    rims = []
    for side, z in [(-1, a[0] - 0.15), (1, d[0] + 0.15)]:
        face, inner, outer = skin(c, side, True)
        # Flat lands separate the periodic spline from the cylindrical
        # tool walls. Only analytic cylinders intersect the original cones.
        ri, ro = c.hub - LAND, c.cavity + LAND
        i, o = ring(ri, z), ring(ro, z)
        u = ring(ri, occ.getCenterOfMass(1, inner)[2])
        v = ring(ro, occ.getCenterOfMass(1, outer)[2])
        dry_tools.append(
            volume(
                [face, cap(inner, u), cap(v, outer), loft(u, i), loft(v, o), cap(o, i)]
            )
        )
        wet, hub, rim = skin(c, side, False)
        wet_faces.extend([wet, cap(hub)])
        rims.append(rim)
    return dry_tools, volume(wet_faces + [loft(*rims)])


def guides():
    tools = []
    for theta in np.arange(6) * np.pi / 3:
        profiles = []
        for z in (-1, 270):
            g, r = guide(z)
            circle = occ.addCircle(
                g * np.cos(theta), g * np.sin(theta), z, r + GUIDE_EXTRA
            )
            profiles.append(occ.addWire([circle]))
        tools.extend(occ.addThruSections(profiles, makeSolid=True, makeRuled=True))
    return tools


def remove(body, tools, stage):
    (result,) = occ.cut([body], tools)[0]
    assert result[0] == 3
    print(stage, occ.getMass(*result), flush=True)
    return result


def build(cells, name, barb):
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    try:
        body = blank(len(cells))
        print("Original blank", occ.getMass(*body), flush=True)
        body = remove(body, guides(), "Original with guides")
        dry, wet = [], []
        for c in cells:
            pair, core = pockets(c)
            dry.extend(pair)
            wet.append(core)
        body = remove(body, dry, "Two recesses per link")
        body = remove(body, wet, "Paired membranes")
        end = cells[-1].station
        bore = occ.addCone(0, 0, -0.5, 0, 0, end + 0.5, airway(-0.5), airway(end))
        body = remove(body, [(3, bore)], "Connected inlet")
        if barb:
            (body,) = occ.fuse([body], [make_barb(BASE)])[0]
        occ.synchronize()
        for dim in (2, 1, 0):
            loose = [
                t
                for t in occ.getEntities(dim)
                if not len(gm.model.getAdjacencies(*t)[0])
            ]
            if loose:
                occ.remove(loose, False)
                occ.synchronize()
        assert not gm.model.getBoundary(gm.model.getBoundary([body]))
        assert occ.getEntities(3) == [body]
        path = str(OUT / (name + ".step"))
        gm.write(path)
        gm.clear()
        (solid,) = occ.importShapes(path)
        occ.synchronize()
        assert solid[0] == 3 and len(occ.getSurfaceLoops(solid[1])[0]) == 1
    finally:
        gm.finalize()
    export(name, mesh_max=0.68, mesh_min=0.11, curvature=32)
    verify_body(name, cells)


if __name__ == "__main__":
    barb = "--first-four" in sys.argv
    cells = PARTS[:4] if barb else PARTS
    name = NAME + ("-1-4-hose" if barb else "")
    folder = ROOT / ("first-four-hose" if barb else "arm")
    if "--plate" in sys.argv:
        from s13_plate import pack

        a, b = BODIES[0][1], BODIES[len(cells) - 1][1]
        pack(folder, cells, name, slope=(b[1] - a[1]) / (b[0] - a[0]))
    elif "--slice" in sys.argv:
        from s13_plate import slice_plate

        slice_plate(folder, name)
    elif "--audit" in sys.argv:
        from s13_audit import audit

        audit(
            folder, cells, edges=EDGES, inlet=(-BARB, BORE) if barb else (0, airway(0))
        )
    else:
        build(cells, name, barb)
