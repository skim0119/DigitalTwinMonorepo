"""Screen sliced toolpaths for air leaks, obstructions and detached layer islands."""

import ctypes as ct
from pathlib import Path
import re
import subprocess
import sys
import numpy as np
from s13_print import sample, FOLDER, EDGES
from direct_stack import LENGTH, guide, airway
from s13_plate import DIAGONAL
from direct_check import CORD

XY = np.array(
    [[np.cos(DIAGONAL), -np.sin(DIAGONAL)], [np.sin(DIAGONAL), np.cos(DIAGONAL)]]
)
ORIGIN = np.array([-9.0, -28.0])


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


def check_guides(paths, heights, R):
    def points(j):
        xyz = np.c_[paths[:, j : j + 2], heights[paths[:, 4].astype(int)]]
        return (xyz - R[:3, 3]) @ R[:3, :3]

    p, q = points(0), points(2)
    print(
        "Model extrusion limits", p[paths[:, 6] == 0].min(0), p[paths[:, 6] == 0].max(0)
    )
    result = []
    for a in np.arange(6) * np.pi / 3:
        xy = np.array([np.cos(a), np.sin(a)])
        start = np.r_[guide(0)[0] * xy, 0]
        axis = np.r_[(guide(LENGTH)[0] - guide(0)[0]) * xy, LENGTH]
        axis /= np.linalg.norm(axis)
        u = q - p
        v = p - start
        u -= (u @ axis)[:, None] * axis
        v -= (v @ axis)[:, None] * axis
        t = np.clip(-(v * u).sum(1) / np.maximum((u * u).sum(1), 1e-14), 0, 1)
        gap = np.linalg.norm(v + t[:, None] * u, axis=1) - np.hypot(
            paths[:, 5] / 2, 0.10
        )
        result.append([min(gap[paths[:, 6] == k]) - CORD for k in (0, 1)])
    print("Cord clearance to model and supports", np.round(result, 3))
    return result


def audit(folder, cells):
    start, end = EDGES[cells[0].number - 1], EDGES[cells[-1].number]
    dx = 0.05

    def ptr(a):
        return ct.c_void_p(a.ctypes.data)

    paths, z = parse(folder / "plate_1.gcode")
    step = np.median(np.diff(z))
    assert np.allclose(np.diff(z), step, atol=1e-4)
    heights = (z + np.r_[0, z[:-1]]) / 2
    R = np.load(folder / "pose.npy")
    print(len(paths), "moves", len(z), "layers", step, "mm", flush=True)
    margins = check_guides(paths, heights, R)
    origin = ORIGIN + start * R[:2, 2] @ XY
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
    U, V = np.ceil([(end - start + 19) / dx, 56 / dx]).astype(int)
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
        np.hypot(cad[..., 0], cad[..., 1]) < airway(start) + 0.37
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
        q = np.arange(start + 1.0, cells[-1].station, 0.04)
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
                view=buf[:, round(-ORIGIN[1] / dx), :] & 7,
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
        header="model_margin_mm,support_margin_mm",
    )

    if (
        islands
        or np.min(margins) <= 0
        or any(row[1:] != [0, 0, len(cells), 0] for row in log)
    ):
        raise ValueError("Review print defects before using this plate")


if __name__ == "__main__":
    audit(FOLDER / sys.argv[1], sample()[0])
