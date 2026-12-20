"""Quadratic meridian mesh of the D20T, with angular averaging at the faces."""

from direct_stack import CELLS, OUT as CAD, LENGTH, airway, taper
import numpy as np
import gmsh as gm
from folds.solver import Model
from shapely.geometry import Polygon

OUT = CAD.parent / "d20t"
OUT.mkdir(exist_ok=True)


def joint(a, b):
    return a.station + (b.station - a.station) * a.radius / (a.radius + b.radius)


def profile(size):
    inner = [(airway(0), 0)]
    outer = [(CELLS[0].hub, 0)]
    for i, c in enumerate(CELLS):
        if i:
            z = joint(CELLS[i - 1], c)
            outer.append((airway(z) + 0.86, z))
        s = np.linspace(0, 1, max(10, int((c.cavity - c.hub) / (0.55 * size))))[:, None]
        for sign in [-1, 1]:

            def curve(dry):
                v = c.surface(sign, dry, s, np.arange(32) * np.pi / 16)
                return list(
                    zip(np.hypot(v[:, :, 0], v[:, :, 1]).mean(1), v[:, :, 2].mean(1))
                )

            a, b = curve(False), curve(True)
            z = c.station + sign * c.half
            a.insert(0, (0 if i == 19 and sign == 1 else airway(a[0][1]), a[0][1]))
            b.append((taper(z), z))
            inner.extend(a[::-sign])
            outer.extend(b[::-sign])
    outer.append((CELLS[-1].hub, LENGTH))
    return inner, outer


def make(size=0.8):
    wet, dry = profile(size)
    loop = wet + [(0, LENGTH)] + dry[::-1]
    assert Polygon(loop).is_valid
    gm.initialize()
    gm.option.setNumber("General.Terminal", 0)
    try:
        geo = gm.model.geo
        points = [geo.addPoint(r, z, 0, size) for r, z in loop]
        lines = [geo.addLine(a, b) for a, b in zip(points, points[1:] + points[:1])]
        geo.addPlaneSurface([geo.addCurveLoop(lines)])
        geo.synchronize()
        mesh = gm.model.mesh
        mesh.generate(2)
        tags, xyz, _ = mesh.getNodes()
        used, idx = np.unique(mesh.getElementsByType(2)[1], return_inverse=True)
        p = xyz.reshape(-1, 3)[
            np.argsort(tags)[np.searchsorted(np.sort(tags), used)], :2
        ]
        edges = [
            np.searchsorted(used, mesh.getElementsByType(1, line)[1]).reshape(-1, 2)
            for line in lines
        ]
        m = Model(
            p,
            idx.reshape(-1, 3),
            {tuple(sorted(v)) for v in np.vstack(edges[: len(wet) - 1])},
        )
        mids = {tuple(sorted((a, b))): c for a, c, b in m.outline}
        m.loop = np.array(
            [[a, mids[tuple(sorted((a, b)))]] for a, b in np.vstack(edges)]
        ).ravel()
        m.tip = np.argmin(np.linalg.norm(m.X - dry[-1], axis=1))
        assert Polygon(m.X[m.loop]).is_valid
        assert m.X[m.edges[-1, -1], 0] < 1e-6
        return m
    finally:
        gm.finalize()


def vm(m, u):
    a, b, c, d, h = np.moveaxis(
        (m.G @ u[m.ids][:, None, :, None])[..., 0] + [1, 0, 0, 1, 1], -1, 0
    )
    J = h * (a * d - b * c)
    assert J.min() > 0
    s = a * a + b * b
    t = c * c + d * d
    v = h * h
    return (
        m.mu
        / J
        * np.sqrt(
            0.5 * ((s - t) ** 2 + (t - v) ** 2 + (v - s) ** 2)
            + 3 * (a * c + b * d) ** 2
        )
    )
