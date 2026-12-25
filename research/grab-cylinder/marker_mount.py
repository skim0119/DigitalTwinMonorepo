"""One-sided R2 targets. CAD and clearance share mm, +X front and +Z toward base."""

import argparse
import csv
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/grab-cylinder/marker-kit-r2"
# Zero-based link -> (lateral peg plane from base, lateral angles, three peg
# end radii, upright radius, upright peg end height above the ring midplane).
# Distinct scalene triangles even when one of the four balls is hidden.
DESIGNS = {
    2: (52.3365, (-47, 47), (36, 38, 43), 28, 17),
    6: (120.600, (-32, 40), (34, 41, 39), 27, 18),
    10: (175.964, (-47, 45), (36, 33, 31), 26, 15),
    18: (258.02, (-30, 41), (23, 38, 27), 24, 11),
}
ARC = 104  # half of the clip, leaves a 152 degree opening on the contact side
PEG = 3.2
THICK = 2.56
BEAM = 2.8
MAST = 1.6
TIP_WALL = 1.28
TIP_ROOT = 10.8


def dot_count(i):
    """Station ID on the base-facing side of the middle spoke."""
    return sorted(DESIGNS).index(i) + 1


def dot_label(i):
    n = dot_count(i)
    return f"{n} dot" if n == 1 else f"{n} dots"


def wall(i):
    return TIP_WALL if i == 18 else THICK


def section(i):
    path = ROOT / "numeric-rigidlink/assets/taper_arm_geometry_joint.csv"
    with path.open(encoding="utf-8-sig") as stream:
        link = list(csv.DictReader(stream))[i + 1]
    if link["Link"] != f"Link {i + 1}":
        raise ValueError("R2 link table mismatch")
    radius = float(link["Outer diameter (mm)"]) / 2
    seat = float(link["Measured distance"]) - DESIGNS[i][0]
    # Same diametral interference as the earlier R2 targets.
    return radius - 0.15, radius - 0.15 + (1.6 if i < 10 else 1.35), seat


def pegs(i):
    _, (a, b), lengths, x, z = DESIGNS[i]
    t = np.deg2rad([a, 0, b])
    dirs = np.column_stack((np.cos(t), np.sin(t), np.zeros(3)))
    return np.vstack((dirs * np.array(lengths)[:, None], [x, 0, z])), np.vstack(
        (dirs, [0, 0, 1])
    )


def profile():
    links = dict(zip(("arm_L1", "arm_L2", "arm_L3", "arm_tip"), DESIGNS, strict=True))
    return dict(
        marker_links=links,
        marker_offsets_mm={
            k: [0, 0, -round(section(i)[2], 4)] for k, i in links.items()
        },
        marker_clip=dict(ball_diameter_mm=3.0, peg_offset_mm=1.5, clearance_mm=0.5),
    )


def register(observations, offset):
    """Recover the clip frame and link endpoint from four unordered body-local balls."""
    cfg = profile()
    cfg["marker_clip"]["peg_offset_mm"] = offset
    cfg["clip_axes_in_body"] = {}
    if set(observations) != set(cfg["marker_links"]):
        raise ValueError("Provide four local ball centers for each named rigid body")
    for name, i in cfg["marker_links"].items():
        measured = np.asarray(observations[name], float)
        if measured.shape != (4, 3) or not np.isfinite(measured).all():
            raise ValueError(f"{name} needs four XYZ rows in mm")
        p, d = pegs(i)
        nominal = p + offset * d
        fits = []
        for order in permutations(measured):
            obs = np.array(order)
            u, _, vt = np.linalg.svd(
                (obs - obs.mean(0)).T @ (nominal - nominal.mean(0))
            )
            rot = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
            origin = obs.mean(0) - rot @ nominal.mean(0)
            err = np.linalg.norm(nominal @ rot.T + origin - obs, axis=1).max()
            fits.append((err, rot, origin))
        fits.sort(key=lambda fit: fit[0])
        error, rot, origin = fits[0]
        if error > 1 or fits[1][0] - error < 0.5:
            raise ValueError(
                f"{name} poor or ambiguous fit. Check station, units and peg seating."
            )
        endpoint = origin + rot @ cfg["marker_offsets_mm"][name]
        cfg["marker_offsets_mm"][name] = endpoint.tolist()
        cfg["clip_axes_in_body"][name] = rot.T[[0, 2]].tolist()
    return cfg


def solid(i):
    import cadquery as cq

    inner, outer, _ = section(i)

    def bed():
        return cq.Workplane("XY", origin=(0, 0, -THICK / 2))

    clip = bed().circle(outer).circle(inner).extrude(wall(i))
    y = 40 * np.tan(np.deg2rad(180 - ARC))
    cut = bed().polyline([(0, 0), (-40, y), (-40, -y)]).close().extrude(THICK)
    clip = clip.cut(cut).edges("|Z").fillet(0.45)
    tips, axes = pegs(i)
    for j, (p, d) in enumerate(zip(tips, axes)):
        if j == 3:
            clip = clip.union(
                bed().center(p[0], 0).circle(MAST).extrude(p[2] - PEG + THICK / 2)
            )
        else:
            start, end = inner + 0.25, np.linalg.norm(p) - PEG
            rib = (
                bed()
                .center((start + end) / 2, 0)
                .rect(end - start, BEAM)
                .extrude(wall(i))
            )
            if i == 18:
                rib = rib.union(
                    bed()
                    .center((TIP_ROOT + end) / 2, 0)
                    .rect(end - TIP_ROOT, BEAM)
                    .extrude(THICK)
                )
            angle = np.rad2deg(np.arctan2(d[1], d[0]))
            clip = clip.union(rib.rotate((0, 0, 0), (0, 0, 1), angle))
        clip = clip.union(
            cq.Solid.makeCylinder(
                1.2, PEG + 0.2, cq.Vector(*(p - (PEG + 0.2) * d)), cq.Vector(*d)
            )
        )
    # Recesses only, so the collision envelope and ball positions stay unchanged.
    dots = [(tips[3, 0] - 3.5 - 2.4 * n, 0) for n in range(dot_count(i))]
    cutters = (
        cq.Workplane("XY", origin=(0, 0, THICK / 2))
        .pushPoints(dots)
        .circle(0.72)
        .extrude(-0.48)
    )
    clip = clip.cut(cutters)
    if len(clip.solids().vals()) != 1 or not clip.val().isValid():
        raise ValueError(f"Invalid solid at link {i + 1}")
    return clip.translate((0, 0, THICK / 2))


def signatures(centers):
    triangles = []
    for points in centers:
        for ids in combinations(range(4), 3):
            p = points[list(ids)]
            triangles.append(np.sort(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)))
    return min(np.linalg.norm(a - b) for a, b in combinations(triangles, 2))


def build(folder, offset):
    import cadquery as cq

    folder.mkdir(parents=True, exist_ok=True)
    cfg = profile()
    cfg["marker_clip"]["peg_offset_mm"] = offset
    (folder / "setup-markers.json").write_text(json.dumps(cfg, indent=2) + "\n")
    centers = []
    assembly = cq.Assembly()
    if signatures([p + offset * d for p, d in map(pegs, DESIGNS)]) < 3:
        raise ValueError("Marker triangles are too similar")
    with (folder / "pegs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "link peg seat_to_end_mm x y z nx ny nz ball_x ball_y ball_z".split()
        )
        for j, i in enumerate(DESIGNS):
            model = solid(i)
            name = f"R2-{i + 1:02d}"
            assembly.add(
                model,
                name=name,
                loc=cq.Location(cq.Vector(35 + (j % 3) * 76, 50 + (j // 3) * 88, 0)),
            )
            for ext in ("step", "stl"):
                cq.exporters.export(
                    model,
                    str(folder / f"{name}.{ext}"),
                    tolerance=0.01,
                    angularTolerance=0.06,
                )
            inner, _, seat = section(i)
            tips, axes = pegs(i)
            centers.append(tips + offset * axes)
            for k, (p, d, c) in enumerate(zip(tips, axes, centers[-1]), 1):
                writer.writerow([i + 1, k, *np.round([seat, *p, *d, *c], 5)])
            print(
                f"{name}  {dot_label(i)}  ID {inner * 2:.2f} mm   {model.val().Volume() / 1000:.2f} cm³"
            )
    cq.exporters.export(
        assembly.toCompound(),
        str(folder / "R2-plate.3mf"),
        tolerance=0.01,
        angularTolerance=0.06,
    )
    print(
        f"Closest three-ball distance signature difference {signatures(centers):.2f} mm"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument(
        "--offset",
        type=float,
        default=1.5,
        help="Seated ball center beyond peg tip, mm",
    )
    parser.add_argument(
        "--register",
        type=Path,
        help="Print setup fields from body-local marker XYZ JSON instead of building CAD",
    )
    args = parser.parse_args()
    if not 0 <= args.offset <= 1.5:
        parser.error("Use 0 to 1.5 mm peg offset")
    if args.register:
        print(
            json.dumps(
                register(json.loads(args.register.read_text()), args.offset), indent=2
            )
        )
    else:
        build(args.out, args.offset)
