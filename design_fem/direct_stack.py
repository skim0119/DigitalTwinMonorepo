"""30-degree SpiRob with a single guide drum and two opposed membranes per cell."""

from pathlib import Path
from dataclasses import dataclass, asdict
import csv
import sys
import numpy as np
import gmsh as gm
from scipy.interpolate import make_interp_spline
from scipy.ndimage import spline_filter1d
from fusion16.profile import BODIES, GUIDE_OFFSETS, GUIDE_RADII, GUIDE_Y, LENGTH

OUT = Path(__file__).resolve().parents[1] / "data/design_fem/direct"
OUT.mkdir(parents=True, exist_ok=True)
ANGLE = np.deg2rad(30)
THICK = 0.74
PHASE = np.pi / 4
occ = gm.model.occ


def guide(z):
    a, b = np.array(GUIDE_OFFSETS), np.array(GUIDE_RADII)
    return a[0] + np.diff(a)[0] * z / GUIDE_Y, b[0] + np.diff(b)[0] * z / GUIDE_Y


def airway(z):
    return 1.35 - 0.65 * z / LENGTH


@dataclass
class Cell:
    number: int
    station: float
    radius: float
    half: float
    hub: float
    cavity: float
    drop: float
    arch: float
    wave: float
    thickness: float = THICK
    neck_wall: float = 0.86

    def surface(self, sign, dry, t, theta):
        # Unrolled four-lobe meridian. Lower cell face mirrors the upper, phased 45°.
        span = self.cavity - self.hub
        r = self.hub + span * t
        phase = 4 * (theta - (PHASE if sign > 0 else 0))
        a = self.arch + self.wave * np.cos(phase)
        fold = np.sin(np.pi * t) ** 2
        slope = (self.drop + np.pi * a * np.sin(2 * np.pi * t)) / span
        twist = -4 * self.wave * fold * np.sin(phase) / r
        half = self.thickness / 2 * np.sqrt(1 + slope * slope + twist * twist)
        mid = (
            self.half
            - self.thickness / 2 * np.hypot(1, self.drop / span)
            - self.drop * (1 - t)
            + a * fold
        )
        z = self.station + sign * (mid + (half if dry else -half))
        return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)


def cells():
    # The original 30° chord centers, measured from the inlet.
    result = []
    for i, (_, b, c, _) in enumerate(BODIES, 1):
        z, R = (b[0] + c[0]) / 2, b[1]
        h = 0.232 * R
        result.append(chamber(i, z, R, h))
    return result


def chamber(
    i,
    z,
    R,
    h,
    *,
    thickness=THICK,
    seal=0.0,
    guide_extra=0.0,
    guide=guide,
    airway=airway,
):
    g, d = guide(z + h)
    cavity = g - d - guide_extra - max(0.80, 0.055 * R, seal)
    hub = max(0.096 * R + 1.01, airway(z - h) + seal)
    span = cavity - hub
    drop = min(0.245 * span, h - 1.39)
    # Limit curvature as the span shrinks instead of scaling the sealing wall.
    scale = min(span / 8.18, (span / 8.18) ** 2)
    return Cell(
        i,
        z,
        R,
        h,
        hub,
        cavity,
        drop,
        1.33 * scale,
        0.55 * scale,
        thickness,
        max(0.86, seal),
    )


CELLS = cells()


def ring(r, z):
    return occ.addCircle(0, 0, z, r)


def cap(*edges):
    return occ.addPlaneSurface([occ.addWire([e], checkClosed=True) for e in edges])


def loft(a, b):
    tags = occ.addThruSections(
        [occ.addWire([e], checkClosed=True) for e in (a, b)],
        makeSolid=False,
        makeRuled=True,
    )
    assert len(tags) == 1 and tags[0][0] == 2
    return tags[0][1]


def skin(c, sign, dry):
    t = np.linspace(0, 1, 19)
    n = 48
    xyz = c.surface(sign, dry, t[:, None], np.arange(n) * 2 * np.pi / n)
    coeff = spline_filter1d(xyz, 3, axis=1, mode="grid-wrap")
    sp = make_interp_spline(t, coeff, axis=0)
    knots, mults = np.unique(sp.t, return_counts=True)
    grid = []
    for row in sp.c:
        pts = [occ.addPoint(*p) for p in row]
        grid.extend(pts + [pts[0]])
    face = occ.addBSplineSurface(grid, n + 1, knotsV=knots, multiplicitiesV=mults)
    edges = occ.getCurveLoops(face)[1]
    bounds = sorted(
        set(abs(int(e)) for loop in edges for e in loop),
        key=lambda e: occ.getMass(1, e),
    )
    planar = [
        e for e in bounds if np.ptp(np.array(occ.getBoundingBox(1, e))[[2, 5]]) < 1e-5
    ]
    assert len(planar) == 2
    return face, *planar


def taper(z, group=CELLS):
    first, last = group[0], group[-1]
    start = first.station - first.half
    end = last.station + last.half
    return first.radius + (last.radius - first.radius) * (z - start) / (end - start)


def drum(c, tapered, group, rim_builder=None, *, airway=airway):
    faces = []
    ends = []
    for sign in (-1, 1):
        dry, hub, outer = skin(c, sign, True)
        wet, inner, wall = skin(c, sign, False)
        z = c.station + sign * c.half
        faces.extend([dry, wet])
        if rim_builder:
            rim = rim_builder(c, sign, z, outer, faces)
            guides = []
        else:
            rim = ring(taper(z, group) if tapered else c.radius, z)
            guides = []
            g, d = guide(z)
            for angle in np.arange(6) * np.pi / 3:
                guides.append(occ.addCircle(g * np.cos(angle), g * np.sin(angle), z, d))
            faces.append(cap(rim, outer, *guides))
        ends.append([hub, inner, wall, rim, *guides])
    faces.extend(loft(a, b) for a, b in zip(ends[0][2:], ends[1][2:]))
    ports = []
    for j, (hub, inner, *_) in enumerate(ends):
        z = occ.getCenterOfMass(1, inner)[2]
        if c is group[-1] and j == 1:
            faces.append(cap(inner))
            ports.append((hub, None))
        else:
            bore = ring(airway(z), z)
            faces.append(cap(inner, bore))
            ports.append((hub, bore))
    return faces, ports


def assemble(
    group,
    tapered=False,
    joints=None,
    rim_builder=None,
    *,
    start_z=None,
    end_z=LENGTH,
    airway=airway,
):
    last_top = last_port = None
    faces = []
    for i, c in enumerate(group):
        print("cell", c.number, flush=True)
        part, ((bottom, inlet), (top, outlet)) = drum(
            c, tapered, CELLS if joints is None else group, rim_builder, airway=airway
        )
        faces.extend(part)
        if not i:
            z = 0 if c.number == 1 else c.station - 0.55 * c.radius
            if start_z is not None:
                z = start_z
            base = ring(c.hub, z)
            port = ring(airway(z), z)
            faces.extend([cap(base, port), loft(base, bottom), loft(port, inlet)])
        else:
            # Taper the hollow joint to a flexural waist between guide drums.
            prev = group[i - 1]
            z = prev.station + (c.station - prev.station) * prev.radius / (
                prev.radius + c.radius
            )
            if joints is not None:
                z = joints[i - 1]
            neck = ring(airway(z) + c.neck_wall, z)
            faces.extend(
                [loft(last_top, neck), loft(neck, bottom), loft(last_port, inlet)]
            )
        last_top, last_port = top, outlet
    z = end_z if outlet is None else c.station + 0.55 * c.radius
    tip = ring(c.hub, z)
    faces.append(loft(top, tip))
    if outlet is None:
        faces.append(cap(tip))
    else:
        end = ring(airway(z), z)
        faces.extend([loft(outlet, end), cap(tip, end)])
    vol = occ.addVolume([occ.addSurfaceLoop(faces, sewing=True)])
    occ.synchronize()
    for dim in [2, 1, 0]:
        loose = [
            e
            for e in gm.model.getEntities(dim)
            if not len(gm.model.getAdjacencies(*e)[0])
        ]
        if loose:
            occ.remove(loose, False)
            occ.synchronize()
    return vol


def build(
    group,
    name,
    tapered=False,
    joints=None,
    rim_builder=None,
    *,
    start_z=None,
    end_z=LENGTH,
    guide_extra=0.0,
    guide=guide,
    airway=airway,
):
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    gm.model.add(name)
    vol = assemble(
        group, tapered, joints, rim_builder, start_z=start_z, end_z=end_z, airway=airway
    )
    if rim_builder:
        # A conical face intersects each tendon bore along a nonplanar curve.
        cutters = []
        for angle in np.arange(6) * np.pi / 3:
            wires = []
            for z in (-1, max(LENGTH, end_z) + 1):
                g, d = guide(z)
                edge = occ.addCircle(
                    g * np.cos(angle), g * np.sin(angle), z, d + guide_extra
                )
                wires.append(occ.addWire([edge]))
            cutters.extend(occ.addThruSections(wires, makeSolid=True, makeRuled=True))
        solids, _ = occ.cut([(3, vol)], cutters)
        assert len(solids) == 1 and solids[0][0] == 3
        vol = solids[0][1]
        occ.synchronize()
    mass = occ.getMass(3, vol)
    print("volume", mass, flush=True)
    assert mass > 0
    file = str(OUT / (name + ".step"))
    gm.write(file)
    gm.clear()
    gm.model.add(name)
    bodies = occ.importShapes(file)
    occ.synchronize()
    print("readback", bodies[:3], len(bodies), occ.getMass(*bodies[0]), flush=True)
    assert (
        len(bodies) == 1
        and bodies[0][0] == 3
        and abs(occ.getMass(*bodies[0]) / mass - 1) < 1e-4
    )
    assert not gm.model.getBoundary(gm.model.getBoundary(bodies))
    gm.finalize()


if __name__ == "__main__":
    with (OUT / "stations.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=asdict(CELLS[0]))
        writer.writeheader()
        writer.writerows(map(asdict, CELLS))
    if "--taper" in sys.argv:
        build(CELLS, "SpiRob-D20T", True)
    elif "test" in sys.argv:
        build(CELLS[:2], "test")
    else:
        build(CELLS, "SpiRob-D20")
