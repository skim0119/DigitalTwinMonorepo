"""Find one orientation per asymmetric marker clip for a complete grasp batch."""

import ctypes as ct
from functools import lru_cache
from itertools import combinations
from xml.sax.saxutils import escape

import numpy as np
from scipy.spatial.transform import Rotation

import marker_mount as mount
import cylinder_r20
from plant import RADII
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import rig


@lru_cache
def native():
    with TemporaryDirectory() as folder:
        out = Path(folder) / "markers.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                "-x", "c++", str(Path(__file__).with_name("marker_clearance.hpp")),
                "-o",
                str(out),
            ],
            check=True,
        )
        return ct.CDLL(str(out))


def cover(i, kit):
    """Overlapping spheres enclosing the clip, pegs and seated reflectors."""
    inner, outer, seat = mount.section(i)
    tips, axes = mount.pegs(i, mount.tip_style(kit))
    balls = [
        [*p, kit["ball_diameter_mm"] / 2] for p in tips + axes * kit["peg_offset_mm"]
    ]

    def beam(start, end, radius, step=2):
        length = np.linalg.norm(end - start)
        n = int(np.ceil(length / step))
        r = np.hypot(radius, length / (2 * n))
        for p in start + (end - start) * ((np.arange(n) + 0.5) / n)[:, None]:
            balls.append([*p, r])

    for p, d in zip(tips[:3], axes[:3]):
        start = d * inner
        if i == 18:
            start = d * mount.TIP_ROOT
            for y in [-0.25, 0.25]:
                offset = np.array([-d[1], d[0], 0]) * mount.BEAM * y
                offset[2] = (mount.TIP_WALL - mount.THICK) / 2
                # The first part of each rib is already inside the annulus.
                beam(
                    d * (outer - 0.2) + offset,
                    start + offset,
                    np.hypot(mount.TIP_WALL / 2, mount.BEAM / 4),
                    0.8,
                )
        beam(start, p, np.hypot(mount.THICK, mount.BEAM) / 2)
    beam(tips[3] * [1, 1, 0] - [0, 0, mount.THICK / 2], tips[3], mount.MAST)
    # Bound both the original plain ring and the deeper snap jaws, allowing
    # for the full nominal deflection of the lips once seated.
    inner, outer, extent = mount.rim_bounds(i, inner, outer)
    cloud = np.array(balls)
    cloud[:, 3] += (
        2
        * np.linalg.norm(cloud[:, :2], axis=1)
        * np.sin(np.deg2rad(rig.CLIP_TOLERANCE / 2))
    )
    half = extent + np.deg2rad(rig.CLIP_TOLERANCE)
    rim = []
    # For each thin annulus take the maximum height of the sloping tip rim.
    edges = np.linspace(inner, outer, 9 if i == 18 else 2)
    for lo, hi in zip(edges, edges[1:]):
        height = mount.rim_height(i, hi)
        r = (lo + hi) / 2
        n = int(np.ceil(2 * half * r / (0.4 if i == 18 else 1.5)))
        radius = np.sqrt(
            (height / 2) ** 2 + ((hi - lo) / 2) ** 2 + hi * r * (half / n) ** 2
        )
        for t in half * ((2 * np.arange(n) + 1) / n - 1):
            rim.append(
                [
                    r * np.cos(t),
                    r * np.sin(t),
                    (height - mount.THICK) / 2,
                    radius,
                ]
            )
    if not np.isfinite(cloud).all():
        raise ValueError("Invalid marker dimensions")
    cloud = np.vstack((cloud, rim))
    cloud[:, 2] += seat
    return cloud


def clock(cloud, angle):
    out = cloud.copy()
    out[:, :3] = Rotation.from_euler("z", angle, degrees=True).apply(cloud[:, :3])
    return out


def minimum_spacing(poses, rows, kit):
    """Closest pair of nominal ball centers anywhere in the predicted motion."""
    centers = []
    for row in rows.values():
        i = row["link"] - 1
        local = clock(cover(i, kit)[:4], row["angle_deg"])[:, :3]
        frames = Rotation.from_quat(poses[:, i, 3:]).as_matrix()
        centers.append(poses[:, i, None, :3] * 1000 + local @ frames.transpose(0, 2, 1))
    balls = np.concatenate(centers, axis=1)
    return float(
        min(
            np.linalg.norm(a - b, axis=1).min()
            for a, b in combinations(balls.transpose(1, 0, 2), 2)
        )
    )


def solve(poses, geometry, cfg):
    """Filter each clock position, then backtrack over pairwise incompatibilities."""
    kit = cfg["marker_clip"]
    links = cfg["marker_links"]
    margin = kit["clearance_mm"]
    p = np.ascontiguousarray(poses, dtype="d")
    if (
        p.ndim != 3
        or p.shape[1:] != (20, 7)
        or not len(p)
        or not np.isfinite(p).all()
        or not np.allclose(np.linalg.norm(p[:, :, 3:], axis=2), 1, atol=1e-6)
    ):
        raise ValueError("Expected complete finite twin poses with unit rotations")
    if set(links.values()) != set(mount.DESIGNS) or len(links) != 4:
        raise ValueError("Expected four R2 clip stations")
    target = np.array(
        [
            *rig.vector(geometry["center_mm"], 3),
            *rig.vector(geometry["axis"], 3),
            rig.radius(cfg["cylinder"]),
            cfg["length_mm"] / 2,
            *(RADII * 1000),
        ],
        dtype="d",
    )
    if not np.isclose(np.linalg.norm(target[3:6]), 1, atol=1e-10, rtol=0):
        raise ValueError("Expected a unit cylinder axis")
    lib = native()
    ptr, num = ct.c_void_p, ct.c_int
    guards = None
    if cfg["cylinder"] == cylinder_r20.NAME:
        guards = np.array(cylinder_r20.exclusions(cfg), dtype="d")
    lib.mount_gap.argtypes = [ptr, num, num, ptr, num, ptr, ct.c_double, ptr]
    lib.mount_gap.restype = ct.c_double
    lib.mount_pair.argtypes = [ptr, num, num, ptr, num, num, ptr, num, ct.c_double]
    lib.mount_pair.restype = ct.c_bool
    options, clouds = {}, {}
    current = {}
    for name, i in links.items():
        front = geometry["clip_axes"][name][0]
        xy = Rotation.from_quat(p[0, i, 3:]).inv().apply(front)
        current[i] = np.degrees(np.arctan2(xy[1], xy[0]))
        template = cover(i, kit)
        if any(
            np.linalg.norm(a[:3] - b[:3]) < 15 for a, b in combinations(template[:4], 2)
        ):
            raise ValueError(f"{name} ball spacing below 15 mm")
        choices = {}
        for angle in range(0, 360, 15):
            cloud = clock(template, angle)
            gap = lib.mount_gap(
                p.ctypes.data,
                len(p),
                i,
                cloud.ctypes.data,
                len(cloud),
                target.ctypes.data,
                margin,
                guards.ctypes.data if guards is not None else None,
            )
            if gap >= margin:
                choices[angle] = gap
                clouds[i, angle] = cloud
        options[i] = choices
    order = sorted(options, key=lambda i: len(options[i]))

    @lru_cache(None)
    def clear(i, a, j, b):
        first, second = clouds[i, a], clouds[j, b]
        return lib.mount_pair(
            p.ctypes.data,
            len(p),
            i,
            first.ctypes.data,
            len(first),
            j,
            second.ctypes.data,
            len(second),
            margin,
        )

    chosen = {}

    def search():
        if len(chosen) == len(order):
            return True
        i = order[len(chosen)]

        def rank(a):
            delta = abs((a - current[i] + 180) % 360 - 180)
            return (delta <= rig.CLIP_TOLERANCE, round(options[i][a], 1), -delta)

        for a in sorted(options[i], key=rank, reverse=True):
            if all(clear(i, a, j, b) for j, b in chosen.items()):
                chosen[i] = a
                if search():
                    return True
                del chosen[i]
        return False

    if not search():
        blocked = [k for k, i in links.items() if not options[i]]
        return {"blocked": ", ".join(blocked) or "clip-to-clip clearance"}
    rows = {}
    for name, i in links.items():
        angle = chosen[i]
        rest = Rotation.from_quat(p[0, i, 3:])
        basis = (rest * Rotation.from_euler("z", angle, degrees=True)).as_matrix()
        rows[name] = dict(
            link=i + 1,
            angle_deg=angle,
            front=basis[:, 0].tolist(),
            up=basis[:, 2].tolist(),
            allowed_deg=list(options[i]),
        )
    return {"mounts": rows, "min_ball_spacing_mm": minimum_spacing(p, rows, kit)}


def top_angle(front):
    """In the motor frame +X is motor 0 (12), +Y points left (9)."""
    x, y, _ = front
    if np.hypot(x, y) < 1e-6:
        return None
    return float(np.degrees(np.arctan2(y, x)))


def instructions(geometry, measured):
    """Display a fixed top view but compute the physical turn about the link."""
    for name, row in sorted(
        geometry["clip_targets"].items(), key=lambda pair: pair[1]["link"]
    ):
        turn, tilt = rig.clip_turn(measured["clip_axes"][name], row)
        angle = top_angle(row["front"])
        label = "Vertical"
        if angle is not None:
            hour, minute = divmod(round(-angle * 2) % 720, 60)
            label = f"{hour or 12}:{minute:02d}"
        if tilt > rig.CLIP_TOLERANCE:
            action = f"Check tilt ({tilt:.1f}°)"
        elif abs(turn) <= rig.CLIP_TOLERANCE:
            action = "Aligned"
        else:
            action = f"{abs(turn):.1f}° " + ("CCW" if turn > 0 else "CW")
        yield name, row["link"], label, angle, turn, action


def guide(job, folder, measured):
    """Print live corrections and draw a self-contained setup sheet."""
    simulated = job["snapshot"].get("synthetic", False)
    label = "SIMULATION" if simulated else "SETUP"
    cfg = job["config"]
    tip = mount.tip_style(cfg["marker_clip"])
    directions = {g[0] for g in cfg["goals"]}
    winding = "CW" if directions == {-1} else "CCW" if directions == {1} else "mixed"
    title = f"{label}   /   {cfg['cylinder']}   /   {winding} grasp   /   {len(job['trials'])} trials   /   {tip} tip   /   {job['session'][:8]}"
    print(f"\n{title}  •  Top view from base to tip. Motor 0 at 12 o’clock.")
    print("Adjust with drives off. Point the upright peg toward the base.")
    if "min_ball_spacing_mm" in job:
        print(f"Minimum predicted ball spacing {job['min_ball_spacing_mm']:.1f} mm")
    else:
        print("No predicted clearance. Check the registered clip positions before running.")
    print("Link   Clip     Body          Target     Turn middle spoke")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="518" viewBox="0 0 1060 518">',
        '<rect width="100%" height="100%" fill="#f5f5ef"/>',
        '<g fill="#192e38" font-family="Arial, sans-serif">',
        f'<text x="32" y="36" font-size="16" font-weight="bold">{escape(title)}</text>',
        '<text x="32" y="76" font-size="26" font-weight="bold">Top view · Motor 0 at 12 o’clock</text>',
        '<text x="1028" y="74" text-anchor="end" font-size="17">Look from base to tip · Count links from the base</text>',
        '<path d="M32 98H1028 M32 449H1028" stroke="#c0ccc8"/>',
    ]
    aligned = True
    for idx, (name, link, clockface, angle, _, action) in enumerate(
        instructions(job["geometry"], measured)
    ):
        dots = mount.dot_label(link - 1)
        print(f"{link:4d}   {dots:7}  {name:12}  {clockface:>8}   {action}")
        aligned &= action == "Aligned"
        current = top_angle(measured["clip_axes"][name][0])
        svg.extend(
            [
                f'<g transform="translate({140 + 260 * idx},270)" text-anchor="middle">',
                f'<text y="-136" font-size="21" font-weight="bold">Link {link:02d} · {dots}</text>',
                f'<text y="-112" font-size="16">{escape(name)}</text>',
                '<circle r="86" fill="white" stroke="#c0ccc8"/>',
            ]
        )
        for hour in range(12):
            t = np.deg2rad(hour * 30)
            svg.append(
                f'<text x="{73 * np.sin(t)}" y="{5 - 73 * np.cos(t)}" font-size="14">{hour or 12}</text>'
            )
        if current is not None:
            svg.append(
                f'<path transform="rotate({-current})" d="M0 0V-61" stroke="#b45b2b" stroke-width="3" stroke-dasharray="5,4"/>'
            )
        if angle is not None:
            svg.append(
                f'<g transform="rotate({-angle})" stroke="#006c66" stroke-width="4">'
            )
            tips, _ = mount.pegs(link - 1, tip)
            for x, y, _ in tips[:3:2]:
                svg.append(
                    f'<path d="M0 0L{-1.33 * y} {-1.33 * x}"/><circle cx="{-1.33 * y}" cy="{-1.33 * x}" r="3" fill="#006c66"/>'
                )
            svg.append(
                '<circle r="12" fill="#e0eeea"/><path d="M0 -12V-55" stroke-width="8"/>'
                '<path d="M-9 -49L0 -62L9 -49Z" stroke="none" fill="#006c66"/>'
            )
            for n in range(mount.dot_count(link - 1)):
                svg.append(
                    f'<circle cy="{-22 - 7 * n}" r="2" stroke="none" fill="white"/>'
                )
            svg.append("</g>")
        svg.extend(
            [
                f'<text y="120" font-size="23" font-weight="bold">{clockface}</text>',
                f'<text y="147" font-size="18">{action}</text></g>',
            ]
        )
    svg.extend(
        [
            '<text x="32" y="488" fill="#006c66" font-size="17">Solid arrow · Aim the dotted spoke here</text>',
            '<text x="405" y="488" fill="#a34820" font-size="17">Dashed · Measured</text>',
            '<text x="1028" y="488" text-anchor="end" font-size="17">Drives off · Upright peg toward the base</text></g></svg>',
        ]
    )
    path = folder / "markers.svg"
    path.write_text("\n".join(svg))
    print("Setup sheet", path)
    return aligned
