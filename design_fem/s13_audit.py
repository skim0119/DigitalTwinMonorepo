"""Screen sliced toolpaths for air leaks, obstructions and detached layer islands."""

import ctypes as ct
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from s13_print import sample, FOLDER, EDGES
from spiral_stack import LENGTH, guide, airway
from s13_plate import DIAGONAL

XY = np.array(
    [[np.cos(DIAGONAL), -np.sin(DIAGONAL)], [np.sin(DIAGONAL), np.cos(DIAGONAL)]]
)
AXIAL_ORIGIN = -9.0


def parse(file):
    x = y = z = w = 0
    rows = []
    heights = []
    feat = "Custom"
    pattern = re.compile(r"([XYE])([-0-9.]+)")
    relative = False
    with file.open() as f:
        for line in f:
            if line.startswith("M83"):
                relative = True
            elif line.startswith("M82"):
                relative = False
            elif line.startswith("; Z_HEIGHT:"):
                z = float(line.split()[-1])
                heights.append(z)
            elif line.startswith("; LINE_WIDTH:"):
                w = float(line.split()[-1])
            elif line.startswith("; FEATURE:"):
                feat = line[11:].strip()
            elif line.startswith(("G1 ", "G0 ")):
                d = {k: float(v) for k, v in pattern.findall(line.split(";")[0])}
                a, b = d.get("X", x), d.get("Y", y)
                if z and (a, b) != (x, y) and d.get("E", 0) > 0 and feat != "Custom":
                    if not relative or w <= 0:
                        raise ValueError("Expected relative E and positive line width")
                    rows.append(
                        (
                            x,
                            y,
                            a,
                            b,
                            len(heights) - 1,
                            w,
                            int(feat.startswith("Support") or feat == "Brim"),
                        )
                    )
                x, y = a, b
            elif line.startswith(("G2 ", "G3 ")) and z and " E" in line:
                raise ValueError("Disable arc fitting for path audit")
    return np.array(rows), np.array(heights)


def check_guides(paths, z, R):
    """Bound the edge clearance of every deposited track to each nominal bore.

    Each track sweeps a disk in bed XY through the full height of its layer.
    A separating plane tangent to the taper bounds the entire extrusion,
    including the path between drums. Positive values certify separation
    within this bead model. Negative results require inspection.
    """
    layer = paths[:, 4].astype(int)
    h = np.diff(z, prepend=0)
    heights = (z - h / 2)[layer]

    def points(j):
        bed = np.c_[paths[:, j : j + 2], heights]
        return (bed - R[:3, 3]) @ R[:3, :3]

    p, q = points(0), points(2)
    gp, rp = guide(p[:, 2])
    gq, rq = guide(q[:, 2])
    dg, dr = (np.array(guide(LENGTH)) - guide(0)) / LENGTH
    result = []
    for a in np.arange(6) * np.pi / 3:
        xy = np.array([np.cos(a), np.sin(a)])
        # Subtract the moving bore center, then take the closest radial
        # direction along the segment as the plane's outward normal.
        v = p[:, :2] - gp[:, None] * xy
        w = q[:, :2] - gq[:, None] * xy
        u = w - v
        t = np.clip(-(v * u).sum(1) / np.maximum((u * u).sum(1), 1e-18), 0, 1)
        d = v + t[:, None] * u
        n = d / np.maximum(np.linalg.norm(d, axis=1)[:, None], 1e-15)
        sep = np.minimum((v * n).sum(1) - rp, (w * n).sum(1) - rq)
        plane = np.c_[n, -dg * (n @ xy) - dr] @ R[:3, :3].T
        reach = (
            np.linalg.norm(plane[:, :2], axis=1) * paths[:, 5]
            + abs(plane[:, 2]) * h[layer]
        ) / 2
        gap = sep - reach
        result.append([gap[paths[:, 6] == k].min(initial=np.inf) for k in (0, 1)])
    print("Full guide clearance to model and supports", np.round(result, 4), flush=True)
    return np.asarray(result)


def guide_sections(folder, buf, cells, R, origin, dx, z):
    """Look down the printed guide bores on the first and last drums."""
    cuts = {}
    for label, cell in [("base", cells[0]), ("tip", cells[-1])]:
        t = np.linspace(-1.08, 1.08, 800) * cell.radius
        x, y = np.meshgrid(t, t)
        xyz = np.stack([x, y, np.full_like(x, cell.station)], axis=-1)
        bed = xyz @ R[:3, :3].T
        i, j = np.moveaxis(
            np.rint((bed[:, :, :2] @ XY - origin) / dx).astype(int), 2, 0
        )
        k = np.searchsorted(z, bed[:, :, 2] + R[2, 3])
        inside = (k < len(z)) & (bed[:, :, 2] + R[2, 3] >= 0)
        cuts[label] = np.where(inside, buf[k.clip(max=len(z) - 1), j, i] & 7, 0)
    np.savez_compressed(folder / "bores.npz", **cuts)


def audit(folder, cells, *, inlet=None, edges=EDGES, half_width=28.0):
    start, end = edges[cells[0].number - 1], edges[cells[-1].number]
    start, port_radius = inlet if inlet is not None else (start, airway(start))
    dx = 0.05

    def ptr(a):
        return ct.c_void_p(a.ctypes.data)

    paths, z = parse(folder / "plate_1.gcode")
    step = np.median(np.diff(z))
    assert np.allclose(np.diff(z), step, atol=1e-4)
    heights = (z + np.r_[0, z[:-1]]) / 2
    R = np.load(folder / "pose.npy")
    print(len(paths), "moves", len(z), "layers", step, "mm", flush=True)
    margins = check_guides(paths, z, R)
    origin = np.array([AXIAL_ORIGIN, -half_width]) + start * R[:2, 2] @ XY
    for j in (0, 2):
        paths[:, j : j + 2] = (paths[:, j : j + 2] - R[:2, 3]) @ XY - origin
    print("Path bounds", paths.min(0), paths.max(0))
    lib = folder / "trace.dylib"
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O3",
            "-dynamiclib",
            str(Path(__file__).with_name("s13_trace.cpp")),
            "-o",
            str(lib),
        ],
        check=True,
    )
    trace = ct.CDLL(str(lib)).audit
    U, V = np.ceil([(end - start + 19) / dx, 2 * half_width / dx]).astype(int)
    shape = (len(z), V, U)
    assert np.prod(shape) < 2**31

    def axis(z0):
        z0 = np.atleast_1d(z0)
        xy = (z0[:, None] * R[:2, 2]) @ XY - origin
        ix, iy = np.rint(xy / dx).astype(int).T
        iz = np.argmin(abs(heights[:, None] - R[2, 3] - z0 * R[2, 2]), axis=0)
        return iz, iy, ix

    # Only close the intended supply opening, inside the inlet wall.
    zi, yi, xi = (a[0] for a in axis(start + 0.72))
    k, j, i = np.mgrid[zi - 20 : zi + 21, yi - 45 : yi + 46, xi - 35 : xi + 36]
    co = (np.stack([i, j], axis=-1) * dx + origin) @ XY.T
    cad = np.concatenate([co, (heights[k] - R[2, 3])[..., None]], axis=-1) @ R[:3, :3]
    plug = (abs(cad[..., 2] - start - 0.72) < 0.12) & (
        np.hypot(cad[..., 0], cad[..., 1]) < port_radius + 0.37
    )
    seed = int(np.ravel_multi_index(axis(cells[0].station), shape)[0])
    log = []
    for factor in (1.0, 0.95):
        buf = np.zeros(shape, np.uint8)
        buf[k[plug], j[plug], i[plug]] = 16
        stats = np.zeros(4)
        status = trace(
            ptr(buf),
            int(U),
            int(V),
            len(z),
            ct.c_double(dx),
            ptr(paths),
            len(paths),
            ct.c_double(factor),
            seed,
            ptr(stats),
            2,
        )
        chambers = buf[axis([c.station for c in cells])] & 4
        q = np.arange(
            start if inlet is not None else start + 1.0, cells[-1].station, 0.04
        )
        blocked = q[(buf[axis(q)] & 3) > 0]
        print(
            "Width",
            factor,
            "flood status",
            status,
            "support voxels",
            stats[3],
            "connected",
            np.count_nonzero(chambers),
            "blocked axis",
            len(blocked),
            flush=True,
        )
        if factor == 1:
            guide_sections(folder, buf, cells, R, origin, dx, z)
            islands = stats[0]
            layer, v, u = np.unravel_index(int(stats[2]), shape)
            print(
                "Islands",
                stats[0],
                "largest mm2",
                stats[1] * dx**2,
                "layer",
                layer + 1,
                "at",
                np.array([u, v]) * dx + origin,
            )
            np.savez_compressed(
                folder / "section.npz",
                view=buf[:, round(half_width / dx), :] & 7,
                z=heights,
                u=np.arange(U) * dx + origin[0],
            )
        log.append([factor, status, stats[3], np.count_nonzero(chambers), len(blocked)])
        del buf
    np.savetxt(
        folder / "flood.csv",
        log,
        delimiter=",",
        header="width_factor,escape_status,support_cells,chambers_connected,axis_obstructions",
    )
    np.savetxt(
        folder / "guides.csv",
        margins,
        delimiter=",",
        header="bore_to_body_mm,bore_to_support_or_brim_mm",
    )

    if (
        islands
        or not np.all(margins > 0)
        or any(row[1:] != [0, 0, len(cells), 0] for row in log)
    ):
        raise ValueError("Review print defects before using this plate")


if __name__ == "__main__":
    audit(FOLDER / sys.argv[1], sample()[0])
