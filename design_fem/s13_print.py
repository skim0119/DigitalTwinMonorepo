"""Print variant of S13 with three nominal bead widths through each membrane."""

import sys
import numpy as np
from scipy.spatial import cKDTree
from direct_stack import OUT, build, chamber, guide
from direct_check import export, verify_body
from spiral_stack import EDGES, DRUMS, rim
from spiral_check import check, probe_step

NAME = "SpiRob-S13P-open"
GUIDE_EXTRA = 0.14
COUPON = NAME + "-coupon"
TIP = NAME + "-tip"
WIDTH = 0.38
WALL = 3 * WIDTH
SEAL = 1.18
PARTS = [
    chamber(
        c.number,
        c.station,
        c.radius,
        c.half,
        thickness=WALL,
        seal=SEAL,
        guide_extra=GUIDE_EXTRA,
    )
    for c in DRUMS
]
FOLDER = OUT.parent / "s13p-open"
FOLDER.mkdir(exist_ok=True)


def sample():
    if "--first-four" in sys.argv:
        return PARTS[:4], NAME + "-1-4"
    if "--coupon" in sys.argv:
        return PARTS[:2], COUPON
    if "--tip" in sys.argv:
        return PARTS[-2:], TIP
    return PARTS, NAME


def dimensions(cells, extra=0.0):
    rows = []
    for c in cells:
        t = np.linspace(0, 1, 151)[:, None]
        a = np.linspace(0, np.pi / 2, 145)
        # One quadrant covers the complete fourfold pattern. The opposing
        # membrane has identical geometry after reflection and clocking.
        wet = c.surface(-1, False, t, a)
        dry = c.surface(-1, True, t, a)
        d = cKDTree(wet.reshape(-1, 3)).query(dry.reshape(-1, 3))[0]
        ligament = np.subtract(*guide(c.station + c.half)) - c.cavity - extra
        gap = 2 * (c.station - wet[:, :, 2].max())
        rows.append([c.number, d.min(), np.median(d), d.max(), ligament, gap])
    return np.array(rows)


if __name__ == "__main__":
    cells, name = sample()
    if name != NAME:
        i, j = cells[0].number, cells[-1].number
        build(
            cells,
            name,
            True,
            EDGES[i:j],
            rim,
            start_z=EDGES[i - 1],
            end_z=EDGES[j],
            guide_extra=GUIDE_EXTRA,
        )
        export(name, mesh_max=0.68, mesh_min=0.11, curvature=32)
        verify_body(name, cells)
        sys.exit()
    values = dimensions(PARTS, GUIDE_EXTRA)
    print(
        "Stock and revised minimum thicknesses",
        dimensions(DRUMS)[:, 1].min(),
        values[:, 1].min(),
    )
    assert np.all(values[:, 1] > 2 * WIDTH) and np.all(values[:, 5] > 1)
    np.savetxt(
        FOLDER / "walls.csv",
        values,
        delimiter=",",
        fmt="%.6f",
        comments="",
        header="chamber,min_mm,median_mm,max_mm,guide_ligament_mm,wet_gap_bound_mm",
    )
    print(
        "Stop contact / bore section / fold margins",
        check(PARTS, GUIDE_EXTRA)[:, 4:].min(0),
    )
    build(PARTS, NAME, True, EDGES[1:-1], rim, guide_extra=GUIDE_EXTRA)
    export(NAME, mesh_max=0.68, mesh_min=0.11, curvature=32)
    verify_body(NAME, PARTS)
    probe_step(NAME, GUIDE_EXTRA)
    print("STEP probes passed")
