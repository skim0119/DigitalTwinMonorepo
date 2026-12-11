"""Quasistatic keyed-channel cleaning benchmark. Geometry uses millimetres."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "numeric-rigidlink"
sys.path.insert(0, str(MODEL))
from spirob.materials.plastic import AngularPlasticity


def centerline(lengths, turns):
    headings = np.cumsum(turns)
    steps = lengths[:, None] * np.column_stack((np.cos(headings), np.sin(headings)))
    return np.vstack(([0., 0.], np.cumsum(steps, axis=0)))


def channel_clearance(nodes, radii, guide, width, spacing):
    # Interior is the union of capsules around the guide segments.
    segments = np.diff(guide, axis=0)
    shortest = np.inf
    for start, end, radius in zip(nodes, nodes[1:], radii):
        length = np.linalg.norm(end - start)
        count = max(1, int(np.ceil(length / spacing)))
        samples = np.linspace(start, end, count + 1)
        offsets = samples[:, None, :] - guide[:-1]
        t = np.clip((offsets * segments).sum(axis=2) / (segments**2).sum(axis=1), 0, 1)
        distances = np.linalg.norm(offsets - t[:, :, None] * segments, axis=2)
        # Distance to a set is 1-Lipschitz between samples.
        worst = distances.min(axis=1).max() + length / (2 * count)
        shortest = min(shortest, width - radius - worst)
    return shortest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=HERE / "scenes/s_channel.json")
    parser.add_argument("--output", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    scene = json.loads(args.scene.read_text())
    with (MODEL / "assets/taper_arm_geometry_joint.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    lengths = np.diff([float(row["Measured distance"]) for row in rows])
    outer = np.array([float(row["Outer diameter (mm)"]) / 2 for row in rows[1:]])
    radii = np.maximum(outer, np.r_[outer[0], outer[:-1]])
    radii[-1] = max(radii[-1], scene["brush_radius_mm"])
    desired = np.radians(scene["joint_turns_deg"])
    if desired.shape != lengths.shape or desired[0] != 0:
        raise ValueError("Specify one turn per link with a fixed first heading of zero")
    guide = centerline(lengths, desired)
    tangent = (guide[-1] - guide[-2]) / lengths[-1]
    pad = guide[-1] + scene["pad_offset_mm"] * np.array([-tangent[1], tangent[0]])
    config = json.loads((MODEL / "configs/newton-plastic.json").read_text())["plasticity"]
    dt = scene["dt_s"]
    steps = round(scene["forming_time_s"] / dt)
    if steps < 1 or dt <= 0 or not np.isclose(steps * dt, scene["forming_time_s"]):
        raise ValueError("Forming time must be a positive integer multiple of dt")
    rate = config["plastic_rate_s_inv"]
    gain = -np.expm1(-rate * steps * dt)
    # Invert the constant-angle hold response and saturate at the fixture stops.
    command = desired / gain + np.sign(desired) * np.radians(config["yield_angle_deg"][0])
    limit = np.radians(scene["forming_limit_deg"])
    angles = np.zeros((len(lengths), 3))
    angles[:, 0] = np.clip(command, -limit, limit)
    report = dict(scene=scene, guide_mm=guide.tolist(), pad_xy_mm=pad.tolist(),
                  forming_turns_deg=np.degrees(angles[:, 0]).tolist(), materials={})
    for name, flow in [("plastic", rate), ("linear_elastic", 0.)]:
        law = AngularPlasticity(angles.shape, dt, config["yield_angle_deg"], flow)
        for _ in range(steps):
            law.update(angles)
        # At zero torque each positive-stiffness spring settles at its rest turn.
        nodes = centerline(lengths, law.reference[:, 0])
        clearance = channel_clearance(nodes, radii, guide, scene["channel_half_width_mm"],
                                      scene["sampling_mm"])
        brush_gap = np.linalg.norm(nodes[-1] - pad) - scene["brush_radius_mm"]
        complete = bool(clearance >= 0 and brush_gap <= 0)
        report["materials"][name] = dict(
            released_nodes_mm=nodes.tolist(), rest_turns_deg=np.degrees(law.reference[:, 0]).tolist(),
            clearance_lower_bound_mm=float(clearance), brush_gap_mm=float(brush_gap),
            cleaned_length_mm=scene["stroke_mm"] if complete else 0, success=complete)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["materials"], indent=2))


if __name__ == "__main__":
    main()
