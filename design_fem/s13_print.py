"""Print variant of S13 with three nominal bead widths through each membrane."""

import sys
import numpy as np
from scipy.spatial import cKDTree
from direct_stack import OUT, build, chamber
from direct_check import export, verify_body
from flange_check import bounds
from spiral_stack import EDGES, DRUMS, rim, guide, airway, FULL_BASE, LENGTH
from spiral_check import check, probe_step

TAG = "S13P-full" if FULL_BASE else "S13P-open"
NAME = "SpiRob-" + TAG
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
        guide=guide,
        airway=airway,
    )
    for c in DRUMS
]
FOLDER = OUT.parent / TAG.lower()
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


def report():
    """Export the actual pivot spacing and the unloaded curl checks."""
    lengths = np.c_[
        [c.number for c in PARTS],
        EDGES[:-1],
        EDGES[1:],
        np.diff(EDGES),
        [2 * c.half for c in PARTS],
    ]
    gaps = bounds(PARTS, EDGES)
    assert np.all(gaps[:, 2] > 0)
    stops = check(PARTS, GUIDE_EXTRA)
    print("Minimum non-neighbor gap bound", gaps[:, 2].min())
    print("Stop contact / bore section / fold margins", stops[:, 4:].min(0))
    for name, rows, header in [
        ("lengths", lengths, "link,start_mm,end_mm,pitch_mm,diaphragm_land_spacing_mm"),
        ("gaps", gaps, "from_link,to_link,lower_bound_mm"),
        (
            "stops",
            stops,
            "joint,pivot_mm,x_mm,y_mm,stop_contact_mm,guide_margin_mm,fold_margin_mm",
        ),
    ]:
        np.savetxt(
            FOLDER / f"{name}.csv",
            rows,
            delimiter=",",
            header=header,
            comments="",
            fmt="%.8g",
        )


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
            guide=guide,
            airway=airway,
        )
        export(name, mesh_max=0.68, mesh_min=0.11, curvature=32)
        verify_body(name, cells, guide=guide)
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
    report()
    build(
        PARTS,
        NAME,
        True,
        EDGES[1:-1],
        rim,
        guide_extra=GUIDE_EXTRA,
        end_z=LENGTH,
        guide=guide,
        airway=airway,
    )
    export(NAME, mesh_max=0.68, mesh_min=0.11, curvature=32)
    verify_body(NAME, PARTS, guide=guide)
    probe_step(NAME, GUIDE_EXTRA)
    print("STEP probes passed")
