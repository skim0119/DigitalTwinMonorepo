"""Four-chamber S13P prototype with the original SpiRob push-on barb."""

from pathlib import Path
import json
import sys
import gmsh as gm
import numpy as np
from direct_stack import OUT, occ
from spiral_stack import guide, airway
from direct_check import export, verify_body
from s13_print import NAME as STOCK, FOLDER as ROOT, PARTS

CELLS = PARTS[:4]
BASE = STOCK + "-1-4"
NAME = BASE + "-hose"
FOLDER = ROOT / "first-four-hose"
FOLDER.mkdir(exist_ok=True)
LENGTH = 9.0
BORE = 0.75


def profile(hub=CELLS[0].hub):
    """(z, radius) in mm. Three-point arcs retain the R0.5 barb blends."""
    # From the archived cycle/out/Pressure-hose-connector.step. The tip and
    # retention radii are the tangent points of a 0.4 slope and two R0.5 arcs.
    tilt = np.arctan(0.4)
    lip = 2.5 - 0.5 * np.sqrt(1 + 0.4**2) - 0.2
    tip = lip - 0.6

    def arc(z, r, a, b):
        return [
            (z + 0.5 * np.cos(t), r + 0.5 * np.sin(t)) for t in np.linspace(a, b, 3)
        ]

    points = [
        (-LENGTH, BORE),
        *arc(-8.5, tip, np.pi, np.pi / 2 + tilt),
        *arc(-7.0, lip, np.pi / 2 + tilt, 0),
        (-6.5, 1.5),
        *arc(-2.5, 2, -np.pi / 2, 0),
        *arc(-1.5, 3, np.pi, np.pi / 2),
        (-0.80, 3.5),
        (0, hub),
        (0, airway(0)),
        (-0.60, BORE),
        (-LENGTH, BORE),
    ]
    return dict(points=points, arcs=[1, 4, 8, 11])


def make_barb(hub=CELLS[0].hub):
    shape = profile(hub)
    points = [occ.addPoint(r, 0, z) for z, r in shape["points"][:-1]]
    points.append(points[0])
    i = 0
    edges = []
    while i < len(points) - 1:
        if i in shape["arcs"]:
            edges.append(occ.addCircleArc(*points[i : i + 3], center=False))
            i += 2
        else:
            edges.append(occ.addLine(*points[i : i + 2]))
            i += 1
    face = occ.addPlaneSurface([occ.addWire(edges, checkClosed=True)])
    (barb,) = [
        s for s in occ.revolve([(2, face)], 0, 0, 0, 0, 0, 1, 2 * np.pi) if s[0] == 3
    ]
    return barb


def build():
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    try:
        (base,) = occ.importShapes(str(OUT / (BASE + ".step")))
        barb = make_barb()
        volume = occ.getMass(*barb)
        (body,) = occ.fuse([base], [barb])[0]
        occ.synchronize()
        assert body[0] == 3 and not gm.model.getBoundary(gm.model.getBoundary([body]))
        print("Added volume", volume, flush=True)
        gm.write(str(OUT / (NAME + ".step")))
        gm.clear()
        (body,) = occ.importShapes(str(OUT / (NAME + ".step")))
        occ.synchronize()
        assert body[0] == 3
        for z in np.linspace(-LENGTH + 0.01, 1, 65):
            assert not gm.model.isInside(*body, [BORE - 0.01, 0, z])
            assert gm.model.isInside(*body, [1.4 if z > -0.6 else 1.0, 0, z])
    finally:
        gm.finalize()
    export(NAME, mesh_max=0.68, mesh_min=0.11, curvature=32)
    verify_body(NAME, CELLS, guide=guide)


if __name__ == "__main__":
    if "--plate" in sys.argv:
        from s13_plate import pack

        pack(FOLDER, CELLS, NAME)
    elif "--slice" in sys.argv:
        from s13_plate import slice_plate

        slice_plate(FOLDER, NAME)
    elif "--audit" in sys.argv:
        from s13_audit import audit

        audit(FOLDER, CELLS, inlet=(-LENGTH, BORE))
    elif "--fusion" in sys.argv:
        template = Path(__file__).with_name("hose_native.py").read_text()
        gm.initialize()
        try:
            added = occ.getMass(*make_barb())
        finally:
            gm.finalize()
        spec = dict(
            added=added,
            profile=profile(),
            base=str(OUT / (BASE + ".step")),
            out=str(FOLDER / NAME),
        )
        (FOLDER / "Prototype.py").write_text(
            template.replace("SPEC = None", "SPEC = " + json.dumps(spec))
        )
    else:
        build()
