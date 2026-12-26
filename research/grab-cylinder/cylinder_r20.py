"""Read-only registration for the 180 mm cylinder with a centered tip ball."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

import rig

NAME = "arm_cyl_r20"
LENGTH = 180
TIP_MARGIN = 10  # mm beyond the single ball center, provisional


def identify(points):
    """The original Motive pivot is the centroid. Reject competing matches."""
    points = np.asarray(points, float)
    r = np.linalg.norm(points, axis=1)
    tips = points[(r > 95) & (r < 115)]
    sides = points[(r > 48) & (r < 72)]
    matches = []
    for tip in tips:
        for i, a in enumerate(sides):
            for b in sides[:i]:
                if not 50 < np.linalg.norm(a - b) < 61:
                    continue
                if np.linalg.norm((tip + a + b) / 3) > 3:
                    continue
                span = tip - (a + b) / 2
                if not 150 < np.linalg.norm(span) < 170:
                    continue
                if abs((a - b) @ span) > 8 * np.linalg.norm(span):
                    continue
                # Stable ordering in body coordinates, independent of world pose.
                matches.append([tip, *sorted([a, b], key=lambda p: p[0])])
    if len(matches) != 1:
        raise ValueError("Expected one unambiguous R20 marker triangle")
    return np.array(matches[0])


def observe():
    sys.path.insert(0, str(rig.ROOT / "stream-mocap"))
    from stream_mocap import Reader

    bodies, clouds = {}, {}

    def stamp(frame):
        t = frame.header.stamp
        return t.sec, t.nanosec

    def poses(frame):
        for body in frame.poses:
            if body.name == NAME:
                p, q = body.pose.position, body.pose.orientation
                bodies[stamp(frame)] = rig.pose([p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def cloud(frame):
        clouds[stamp(frame)] = np.frombuffer(frame.data, "<f4").reshape(-1, 3)

    with Reader(poses=poses, cloud=cloud, latest=False) as reader:
        end = time.monotonic() + 1
        while time.monotonic() < end:
            reader.poll(0.05)
    samples = []
    paired = bodies.keys() & clouds.keys()
    for key in paired:
        origin, rotation = bodies[key]
        try:
            samples.append(identify((clouds[key] * 1000 - origin) @ rotation))
        except ValueError:
            continue
    if len(samples) < max(20, 0.8 * len(paired)):
        raise ValueError(f"Only {len(samples)}/{len(paired)} valid R20 frames")
    points = np.median(samples, axis=0)
    if np.percentile(np.linalg.norm(samples - points, axis=2), 95) > 1.5:
        raise ValueError("Unstable R20 marker geometry")
    return points, len(samples)


def registration(points, offset):
    tip, a, b = identify(points)
    axis = tip - (a + b) / 2
    span = np.linalg.norm(axis)
    axis /= span
    if not 0 <= offset <= 25:
        raise ValueError("Expected tip face to ball center distance in mm (0–25)")
    return dict(
        cylinder=NAME,
        length_mm=LENGTH,
        center_in_body_mm=(tip - (LENGTH / 2 + offset) * axis).tolist(),
        axis_in_body=axis.tolist(),
        r20_markers_mm=[tip.tolist(), a.tolist(), b.tolist()],
        r20_tip_offset_mm=offset,
        r20_side_z_mm=float(LENGTH / 2 + offset - span),
    )


def approach_normal(geom, length=LENGTH):
    """Horizontal direction from the hanging arm to the finite cylinder."""
    center = np.asarray(geom["center_mm"])
    axis = np.asarray(geom["axis"])
    xy = axis[:2]
    station = np.clip(-center[:2] @ xy / max(xy @ xy, 1e-9), -length / 2, length / 2)
    normal = np.r_[center[:2] + station * xy, 0.0]
    return normal / max(np.linalg.norm(normal), 1e-9)


def exclusions(cfg):
    """Radius and axial limits in mm for arm links and attached clips."""
    radius = rig.radius(cfg["cylinder"])
    half = cfg["length_mm"] / 2
    return (
        (radius + 25, -np.inf, cfg["r20_side_z_mm"] + 20),
        (radius, half - 10, half + cfg["r20_tip_offset_mm"] + TIP_MARGIN),
    )


def tip_clearance(start, end, axis, cfg, link_radius):
    """Lower bound in mm between link capsules and the centered ball and post."""
    # A sphere about the post midpoint encloses the face-to-ball segment
    # dilated by TIP_MARGIN, including the case of a flush-mounted ball.
    half_post = cfg["r20_tip_offset_mm"] / 2
    center = axis * (cfg["length_mm"] / 2 + half_post)
    direction = end - start
    length2 = np.sum(direction**2, axis=2)
    fraction = np.sum((center - start) * direction, axis=2) / np.maximum(length2, 1e-12)
    nearest = start + np.clip(fraction, 0, 1)[..., None] * direction
    gap = np.linalg.norm(nearest - center, axis=2) - link_radius - half_post - TIP_MARGIN
    if len(gap) == 1:
        return float(gap.min())
    # Under linear interpolation each segment point moves at most half the
    # larger endpoint displacement from the nearer sample.
    travel = np.maximum(
        np.linalg.norm(np.diff(start, axis=0), axis=2),
        np.linalg.norm(np.diff(end, axis=0), axis=2),
    )
    return float((np.minimum(gap[:-1], gap[1:]) - travel / 2).min())


def check_path(poses, geom, cfg, radii, *, margins=None):
    """Check the whole route and optionally report guard margins in mm."""
    z = np.asarray(geom["axis"])
    end = poses[..., :3] * 1000 - geom["center_mm"]
    start = np.empty_like(end)
    start[:, 1:] = end[:, :-1]
    start[:, 0] = -np.asarray(geom["center_mm"])
    mid = (start + end) / 2
    link_radius = 1000 * np.maximum(radii, np.r_[radii[0], radii[:-1]])
    bound = np.linalg.norm(end - start, axis=2) / 2 + link_radius
    axial = mid @ z
    offset = mid - axial[..., None] * z
    radial = np.linalg.norm(offset, axis=2)
    # The support continues indefinitely. The free end stops at the ball.
    guards = exclusions(cfg)
    for name, (radius, lo, hi) in zip(("mount", "tip marker"), guards, strict=True):
        if name == "tip marker" and cfg.get("point_tip") and cfg["cylinder"] == NAME:
            clearance = tip_clearance(start, end, z, cfg, link_radius)
            if not np.isfinite(clearance) or clearance <= 0:
                raise ValueError("Insufficient clearance to the R20 tip marker or post.")
            if margins is not None:
                margins[name] = clearance
                axial_gap = np.maximum(lo - axial, axial - hi)
                margins["tip band"] = float(
                    (np.maximum(radial - radius, axial_gap) - bound).min()
                )
            continue
        if margins is not None:
            # Conservative separation of the existing link bounds from each
            # expanded guard. A positive margin does not relax the crossing rule.
            axial_gap = np.maximum(lo - axial, axial - hi)
            margins[name] = float((np.maximum(radial - radius, axial_gap) - bound).min())
        if np.any(
            (axial + bound >= lo) & (axial - bound <= hi) & (radial <= radius + bound)
        ):
            raise ValueError(f"Predicted arm path enters the R20 {name} exclusion zone.")

    # A wide detour can miss the support and still go around the wrong end.
    # Cut the near/far dividing plane beyond the two-marker face. Include
    # crossings between samples, in either direction, on every link.
    length = cfg["length_mm"]
    normal = approach_normal(geom, length)
    normal -= z * (normal @ z)
    norm = np.linalg.norm(normal)
    if norm < 1e-6:
        # On-axis placement has no preferred azimuth. No unambiguous
        # mount-side bypass is available.
        if np.any(axial - bound <= -length / 2):
            raise ValueError("No clear approach past the R20 mount.")
        return np.zeros(len(poses), bool)
    normal /= norm
    side = offset @ normal
    behind = axial - bound <= -length / 2
    across = np.abs(side) <= bound
    swept = (side[:-1] * side[1:] <= 0) & (behind[:-1] | behind[1:])
    if np.any(behind & across) or np.any(swept):
        raise ValueError("Route around the single-marker tip, never around the mount.")
    # Label actual centerline crossings, not just a nearby bounding sphere.
    crosses = (start @ normal) * (end @ normal) <= 0
    return ((axial - bound > guards[1][2]) & crosses).any(axis=1)


def read_spirob():
    data = subprocess.check_output(
        ["ssh", "-o", "BatchMode=yes", "spirob",
         "cd ~/spirob_py_code && .venv/bin/python research/grab-cylinder/cylinder_r20.py"],
        timeout=12,
    )
    return identify(json.loads(data)["r20_markers_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tip-offset-mm", type=float)
    parser.add_argument("--profile", type=Path, help="Existing setup to merge into stdout")
    parser.add_argument("--spirob", action="store_true", help="Read markers over SSH")
    args = parser.parse_args()
    if args.spirob:
        points = read_spirob()
    else:
        points, count = observe()
        print(f"{count} matched frames", file=sys.stderr)
    if args.tip_offset_mm is None:
        if args.profile:
            parser.error("--profile requires --tip-offset-mm")
        result = dict(cylinder=NAME, r20_markers_mm=points.tolist())
    else:
        result = json.loads(args.profile.read_text()) if args.profile else {}
        result.update(registration(points, args.tip_offset_mm))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
