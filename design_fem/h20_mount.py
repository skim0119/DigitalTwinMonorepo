"""Integrate the Fusion Spirob_thinner_backbone mount with H20, in axial mm."""

from pathlib import Path
import json
import sys
import gmsh as gm
import numpy as np
from direct_stack import OUT, occ, guide, airway
from direct_check import export, verify_body
from hollow20 import BODIES, NAME, ROOT, PARTS, BASE, GUIDE_EXTRA, EDGES
from s13_hose import make_barb, profile, LENGTH as BARB, BORE

DIR = ROOT / "mount"
DIR.mkdir(exist_ok=True)
BACK = -10.5
FRONT = -1.5
HOLDER = "Base_holder-hose-clearance"
CLEARANCE = 4.5
# Clock the six reference guides onto H20. Of the two distinct 60° choices
# only this one seats the three mounting tabs in the holder.
PLATE_ANGLE = -30.179
HOLDER_ANGLE = 11.282371691588
DEPTH = 4.3


def single(items):
    (s,) = items
    assert s[0] == 3
    return s


def cylinder(r, z1, z2, x=0, y=0):
    return 3, occ.addCylinder(x, y, z1, 0, 0, z2 - z1, r)


def keep_one(source, nominal):
    solids = occ.importShapes(str(DIR / (source + ".step")))
    chosen = single([s for s in solids if abs(occ.getMass(*s) - nominal) < 0.1])
    occ.remove([s for s in solids if s != chosen], recursive=True)
    return chosen


def plate():
    mount = keep_one("Spirob_thinner_backbone", 18429.545)
    occ.rotate([mount], 0, 0, 0, 1, 0, 0, np.pi / 2)
    occ.rotate([mount], 0, 0, 0, 0, 0, 1, np.deg2rad(PLATE_ANGLE))
    occ.synchronize()
    # Replace only the original cylindrical guide walls. The mating scallops,
    # bayonet lands and three blind sockets are carried through from Body49.
    centers = []
    for d, t in gm.model.getBoundary([mount], oriented=False):
        if gm.model.getType(d, t) == "Cylinder":
            x, y, z = occ.getCenterOfMass(d, t)
            if abs(np.hypot(x, y) - 15.34) < 0.01:
                centers.append((x, y))
    assert len(centers) == 6
    plugs = [cylinder(1.15, BACK, FRONT, x, y) for x, y in centers]
    plugs.append(cylinder(2.85, BACK, FRONT))
    mount = single(occ.fuse([mount], plugs)[0])
    cutters = []
    for theta in np.arange(6) * np.pi / 3:
        wires = []
        for z in [BACK - 1, FRONT + 1]:
            g, r = guide(z)
            ring = occ.addCircle(
                g * np.cos(theta), g * np.sin(theta), z, r + GUIDE_EXTRA
            )
            wires.append(occ.addWire([ring]))
        cutters.extend(occ.addThruSections(wires, makeSolid=True, makeRuled=True))
    mount = single(occ.cut([mount], cutters)[0])
    mount = single(occ.fuse([mount], [cylinder(BASE, FRONT, 0)])[0])
    mount = single(occ.cut([mount], [cylinder(airway(0), BACK - 1, 1)])[0])
    print("Integrated mount mm3", occ.getMass(*mount), flush=True)
    return mount


def holder():
    bodies = occ.importShapes(str(DIR / "Base_holder.step"))
    assert len(bodies) == 4
    main = single([s for s in bodies if abs(occ.getMass(*s) - 29595.546) < 0.1])
    before = occ.getMass(*main)
    cut = single(occ.cut([main], [cylinder(CLEARANCE, 3.8, 6.0)])[0])
    assert abs(before - occ.getMass(*cut) - np.pi * CLEARANCE**2 * 1.2) < 0.01
    occ.synchronize()
    gm.write(str(DIR / (HOLDER + ".step")))
    gm.clear()


def check_fit(mount):
    # In the holder coordinate system the arm points down and the hose up.
    # Register the outer flange face on the back of the holder recess.
    housing = occ.importShapes(str(DIR / (HOLDER + ".step")))
    assert len(housing) == 4
    occ.rotate(housing, 0, 0, 0, 1, 0, 0, np.pi)
    occ.translate(housing, 0, 0, BACK + DEPTH)
    occ.rotate(housing, 0, 0, 0, 0, 0, 1, np.deg2rad(HOLDER_ANGLE))
    shared = occ.intersect([mount], housing, removeObject=False, removeTool=False)[0]
    assert not shared, shared
    # Verify all six extended nominal bores also pass through the holder lid.
    for z in np.linspace(BACK - 1.2, BACK, 13):
        g, r = guide(z)
        assert 1.5 - abs(g - 15.33) - r > 0.25
    occ.remove(housing, recursive=True)
    occ.synchronize()
    print("No seated holder interference", flush=True)


def build(four, name):
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    try:
        if four:
            holder()
        mount = plate()
        source = NAME + ("-1-4-hose" if four else "")
        h20 = single(occ.importShapes(str(OUT / (source + ".step"))))
        if four:
            # Remove the former inlet at its original flush mounting face.
            h20 = single(
                occ.cut([h20], [(3, occ.addBox(-10, -10, -12, 20, 20, 12))])[0]
            )
        base = single(occ.fuse([mount], [h20])[0])
        assert occ.getEntities(3) == [base]
        occ.synchronize()
        gm.write(str(DIR / (name + "-base.step")))
        barb = make_barb(BASE)
        added = occ.getMass(*barb)
        occ.translate([barb], 0, 0, BACK)
        body = single(occ.fuse([base], [barb])[0])
        occ.synchronize()
        if four:
            check_fit(body)
        assert occ.getEntities(3) == [body]
        # The source has three blind holes ending in zero-radius cone apices.
        residual = gm.model.getBoundary(gm.model.getBoundary([body]))
        assert all(occ.getMass(dim, abs(tag)) < 1e-7 for dim, tag in residual)
        path = str(OUT / (name + ".step"))
        gm.write(path)
        gm.clear()
        solid = single(occ.importShapes(path))
        occ.synchronize()
        assert len(occ.getSurfaceLoops(solid[1])[0]) == 1
        for z in np.linspace(BACK - BARB + 0.01, 1, 80):
            assert not gm.model.isInside(*solid, [BORE - 0.01, 0, z])
            assert gm.model.isInside(*solid, [1.45 if z > BACK - 0.6 else 1.0, 0, z])
    finally:
        gm.finalize()
    fusion(four, name, added)
    export(name, mesh_max=0.68, mesh_min=0.11, curvature=32)
    cells = PARTS[:4] if four else PARTS
    verify_body(name, cells, guide_sets=len(cells) + 1)


def fusion(four, name, added):
    template = Path(__file__).with_name("hose_native.py").read_text()
    meridian = profile(BASE)
    meridian["points"] = [(z + BACK, r) for z, r in meridian["points"]]
    n = 4 if four else 20
    spec = dict(
        profile=meridian,
        added=added,
        base=str(DIR / (name + "-base.step")),
        out=str(DIR / name),
        title=f"SpiRob H20 | {n} links with base mount and hose",
        body=f"{n} chambers | backbone mount | six open guides",
        target=(EDGES[n] + BACK - BARB) / 20,
    )
    (DIR / (name + ".py")).write_text(
        template.replace("SPEC = None", "SPEC = " + json.dumps(spec))
    )


def support_tabs(mid, normals, pose):
    # Support the stepped edges outside the tendon circle, including the
    # two corners that otherwise start in midair alongside the lower tab.
    return (
        (mid[:, 2] < FRONT + 0.001)
        & (np.hypot(*mid[:, :2].T) > 18.5)
        & (mid[:, :2] @ pose[2, :2] < 0)
        & (normals @ pose[2, :3] < -0.5)
    )


if __name__ == "__main__":
    four = "--first-four" in sys.argv
    name = NAME + ("-1-4" if four else "") + "-mount"
    folder = DIR / "first-four"
    if "--plate" in sys.argv:
        from s13_plate import pack

        assert four
        a, b = BODIES[0][1], BODIES[3][1]
        pack(
            folder,
            PARTS[:4],
            name,
            guide_sets=5,
            roll=30,
            slope=(b[1] - a[1]) / (b[0] - a[0]),
            extra_support=support_tabs,
        )
    elif "--slice" in sys.argv:
        from s13_plate import slice_plate

        assert four
        slice_plate(folder, name)
    elif "--audit" in sys.argv:
        from s13_audit import audit

        assert four
        audit(folder, PARTS[:4], edges=EDGES, inlet=(BACK - BARB, BORE), half_width=36)
    else:
        build(four, name)
