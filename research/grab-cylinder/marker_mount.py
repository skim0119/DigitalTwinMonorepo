"""One-sided R2 targets. CAD and clearance share mm, +X front and +Z toward base."""

import argparse
import csv
import json
from itertools import combinations, permutations
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/grab-cylinder/marker-kit-bevel"
# Zero-based link -> (lateral peg plane from base, lateral angles, three peg
# end radii, upright radius, upright peg end height above the ring midplane).
# Distinct scalene triangles even when one of the four balls is hidden.
DESIGNS = {
    2: (52.3365, (-47, 47), (36, 38, 43), 28, 17),
    6: (120.600, (-32, 40), (34, 41, 39), 27, 18),
    10: (175.964, (-47, 45), (36, 33, 31), 26, 15),
    18: (258.02, (-39, 53), (38, 38, 38), 17, 7),
}
ORIGINAL_TIP = ((-30, 41), (23, 38, 27), 24, 11)


class Jaw(NamedTuple):
    width: float  # radial band width in mm
    degrees: float  # angle of the rounded jaw center from the middle spoke
    lip: float  # additional inward projection in mm
    interference: float = 0.15  # radial fit on the cylindrical land in mm


# Link 3 adds 0.10 mm on either side of the original band centerline.
# The angular budget on link 11 is particularly tight during wrapping.
JAWS = {
    2: Jaw(2.15, 113, 0.24, interference=0.25),
    6: Jaw(1.85, 112, 0.20),
    10: Jaw(1.60, 107, 0.16),
    18: Jaw(1.85, 109, 0.12),
}
PEG = 3.2
THICK = 2.56
BEAM = 2.8
MAST = 1.6
TIP_WALL = 2.08
TIP_LAND = 1.44
TIP_BEVEL_RADIUS = 7.55
TIP_ROOT = 10.8


def dot_count(i):
    """Station ID on the base-facing side of the middle spoke."""
    return sorted(DESIGNS).index(i) + 1


def dot_label(i):
    n = dot_count(i)
    return f"{n} dot" if n == 1 else f"{n} dots"


def wall(i):
    return TIP_WALL if i == 18 else THICK


def rim_height(i, radius):
    """Height from the flat print face, including the 45° tip relief."""
    if i != 18:
        return THICK
    return np.clip(TIP_LAND + radius - TIP_BEVEL_RADIUS, TIP_LAND, TIP_WALL)


def section(i):
    path = ROOT / "numeric-rigidlink/assets/taper_arm_geometry_joint.csv"
    with path.open(encoding="utf-8-sig") as stream:
        link = list(csv.DictReader(stream))[i + 1]
    if link["Link"] != f"Link {i + 1}":
        raise ValueError("R2 link table mismatch")
    radius = float(link["Outer diameter (mm)"]) / 2
    seat = float(link["Measured distance"]) - DESIGNS[i][0]
    inner = radius - JAWS[i].interference
    return inner, inner + JAWS[i].width, seat


def jaw(i, outer):
    """Polar location and radius of the round end tangent to the outer band."""
    spec = JAWS[i]
    radius = (spec.width + spec.lip) / 2
    return outer - radius, np.deg2rad(spec.degrees), radius


def rim_bounds(i, inner, outer):
    """Free bore through seated outer radius, and angular extent in radians."""
    distance, angle, radius = jaw(i, outer)
    spec = JAWS[i]
    return (
        inner - spec.lip,
        outer + spec.interference + spec.lip,
        angle + np.arcsin(radius / distance),
    )


def tip_style(kit):
    # Unversioned profiles came from the original four-clip plate.
    style = kit.get("tip", "original")
    if style not in ("original", "wide"):
        raise ValueError("R2 tip must be original or wide")
    return style


def pegs(i, tip="wide"):
    (a, b), lengths, x, z = (
        ORIGINAL_TIP if i == 18 and tip == "original" else DESIGNS[i][1:]
    )
    t = np.deg2rad([a, 0, b])
    dirs = np.column_stack((np.cos(t), np.sin(t), np.zeros(3)))
    return np.vstack((dirs * np.array(lengths)[:, None], [x, 0, z])), np.vstack(
        (dirs, [0, 0, 1])
    )


def profile(tip="wide"):
    links = dict(zip(("arm_L1", "arm_L2", "arm_L3", "arm_tip"), DESIGNS, strict=True))
    return dict(
        marker_links=links,
        marker_offsets_mm={
            k: [0, 0, -round(section(i)[2], 4)] for k, i in links.items()
        },
        marker_clip=dict(
            ball_diameter_mm=3.0, peg_offset_mm=1.5, clearance_mm=0.5, tip=tip
        ),
    )


def locate(i, balls, offset=1.5, tip="wide"):
    """Recover a known station's center and directed plane in the input frame (mm)."""
    measured = np.asarray(balls, float)
    if measured.shape not in ((3, 3), (4, 3)) or not np.isfinite(measured).all():
        raise ValueError("Expected three or four finite XYZ rows in mm")
    p, d = pegs(i, tip)
    nominal = p + offset * d
    # All possible correspondences, including one missing reflector. Use
    # the proper rotation so a mirrored assignment cannot flip the normal.
    templates = nominal[list(permutations(range(4), len(measured)))]
    means = templates.mean(axis=1)
    center = measured.mean(axis=0)
    u, _, vt = np.linalg.svd((measured - center).T @ (templates - means[:, None]))
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    rotations = u @ vt
    fitted = (templates - means[:, None]) @ rotations.transpose(0, 2, 1) + center
    errors = np.linalg.norm(fitted - measured, axis=2).max(axis=1)
    best, second = np.argsort(errors)[:2]
    if errors[best] > 1 or errors[second] - errors[best] < 0.5:
        raise ValueError(
            f"Link {i + 1} poor or ambiguous fit. Check station, tip, units and peg seating."
        )
    rot = rotations[best]
    return dict(
        center_mm=(center - rot @ means[best]).tolist(),
        normal=rot[:, 2].tolist(),
        front=rot[:, 0].tolist(),
        max_error_mm=float(errors[best]),
    )


def register(observations, offset, tip="wide"):
    """Recover the clip frame and link endpoint from four unordered body-local balls."""
    cfg = profile(tip)
    cfg["marker_clip"]["peg_offset_mm"] = offset
    cfg["clip_axes_in_body"] = {}
    if set(observations) != set(cfg["marker_links"]):
        raise ValueError("Provide four local ball centers for each named rigid body")
    for name, i in cfg["marker_links"].items():
        if np.shape(observations[name]) != (4, 3):
            raise ValueError(f"{name} needs four XYZ rows in mm")
        pose = locate(i, observations[name], offset, tip)
        endpoint = np.asarray(pose["center_mm"]) - section(i)[2] * np.asarray(
            pose["normal"]
        )
        cfg["marker_offsets_mm"][name] = endpoint.tolist()
        cfg["clip_axes_in_body"][name] = [pose["front"], pose["normal"]]
    return cfg


def band(i):
    """Mirror one continuous, tangent jaw profile about the middle spoke."""
    import cadquery as cq

    inner, outer, _ = section(i)
    distance, angle, radius = jaw(i, outer)
    # A concave blend is tangent to the bore internally and to the lip
    # externally. Avoid a sharp corner where the loaded jaw meets the ring.
    blend = 2.4
    d = inner - blend
    delta = np.arccos((distance**2 + d**2 - (radius + blend) ** 2) / (2 * distance * d))

    def polar(r, a):
        return r * np.array([np.cos(a), np.sin(a)])

    end = polar(distance, angle)
    center = polar(d, angle - delta)
    joint = center + (end - center) * blend / (radius + blend)
    bore = polar(inner, angle - delta)
    mid = (joint + bore) / 2 - center
    blend_mid = center + mid * blend / np.linalg.norm(mid)
    lead = end + polar(radius, angle + np.pi / 2)
    edge = polar(outer, angle)

    def mirror(p):
        return (p[0], -p[1])

    ring = (
        cq.Workplane("XY", origin=(0, 0, -THICK / 2))
        .moveTo(*mirror(edge))
        .threePointArc((outer, 0), tuple(edge))
        .threePointArc(tuple(lead), tuple(joint))
        .threePointArc(tuple(blend_mid), tuple(bore))
        .threePointArc((inner, 0), mirror(bore))
        .threePointArc(mirror(blend_mid), mirror(joint))
        .threePointArc(mirror(lead), mirror(edge))
        .close()
        .extrude(wall(i))
    )
    if i == 18:
        # Keep the bore low next to link 18, leaving a tall outer shoulder.
        rise = TIP_WALL - TIP_LAND
        ring = ring.cut(
            cq.Solid.makeCone(
                TIP_BEVEL_RADIUS,
                TIP_BEVEL_RADIUS + rise,
                rise,
                cq.Vector(0, 0, TIP_LAND - THICK / 2),
            )
        )
    return ring


def solid(i):
    import cadquery as cq

    inner, _, _ = section(i)

    def bed():
        return cq.Workplane("XY", origin=(0, 0, -THICK / 2))

    clip = band(i)
    tips, axes = pegs(i)
    for j, (p, d) in enumerate(zip(tips, axes)):
        if j == 3:
            clip = clip.union(
                bed().center(p[0], 0).circle(MAST).extrude(p[2] - PEG + THICK / 2)
            )
        else:
            start, end = inner + 0.25, np.linalg.norm(p) - PEG
            if i == 18:
                start = TIP_BEVEL_RADIUS + TIP_WALL - TIP_LAND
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
    # On the wide tip the four dots are outboard of the shorter mast.
    sign = 1 if i == 18 else -1
    dots = [(tips[3, 0] + sign * (3.5 + 2.4 * n), 0) for n in range(dot_count(i))]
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
    samples = cq.Assembly()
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
            samples.add(
                band(i),
                name=name,
                loc=cq.Location(cq.Vector(25 + 40 * j, 25, THICK / 2)),
            )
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
    for plate, filename in ((assembly, "R2-plate.3mf"), (samples, "R2-fit.3mf")):
        cq.exporters.export(
            plate.toCompound(),
            str(folder / filename),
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--register",
        type=Path,
        help="Print setup fields from body-local marker XYZ JSON instead of building CAD",
    )
    mode.add_argument(
        "--locate",
        type=Path,
        help="Locate known clips from XYZ rows keyed by body name",
    )
    parser.add_argument("--tip", choices=("wide", "original"), default="wide")
    args = parser.parse_args()
    if not 0 <= args.offset <= 1.5:
        parser.error("Use 0 to 1.5 mm peg offset")
    if args.register or args.locate:
        observations = json.loads((args.register or args.locate).read_text())
        if args.register:
            result = register(observations, args.offset, args.tip)
        else:
            links = profile(args.tip)["marker_links"]
            if not observations or not set(observations) <= set(links):
                parser.error("Expected ball positions keyed by known clip names")
            result = {
                name: locate(links[name], balls, args.offset, args.tip)
                for name, balls in observations.items()
            }
        print(json.dumps(result, indent=2))
    elif args.tip == "original":
        parser.error(
            "Use --tip original with --locate or --register for the first print"
        )
    else:
        build(args.out, args.offset)
