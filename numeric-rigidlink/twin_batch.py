"""Run exported twin sessions or motor trajectories without servers or rendering."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import warp as wp
from contacts import touching
from environment import colliders, load_scene, scene_data
from instrumentation import LoadCells, Mocap, Plant, tendon_response
from simulation import build_simulation
from spirob.config import load_config
from spirob.data import interpolate_commands, read_command_csv
from spirob.paths import ROOT
from spirob.twin_config import (
    load_settings,
    model_path,
    motor_mapping,
    validate_settings,
)


def motor_case(path, profile, scene=None, config=None):
    """Read piecewise-linear absolute step positions in motor order."""
    settings = load_settings(profile)
    runtime = settings.get("runtime", {})
    cfg = load_config(
        config or model_path(runtime.get("model_config", "configs/digital-twin.json"))
    )
    if "device" in runtime:
        cfg["solver"]["device"] = runtime["device"]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = ["time_s", *(f"motor_{i}" for i in range(6))]
        if next(rows, None) != header:
            raise ValueError("Expected " + ",".join(header))
        frames = np.asarray(list(rows), dtype=float)
    mapping = motor_mapping(
        ROOT.parent / "experiment-runner/experiment_runner/config.ini"
    )
    assets = load_scene(scene.read_bytes()) if scene else ()
    return dict(
        version=1,
        model=cfg,
        settings=settings,
        mapping=mapping,
        scene=scene_data(assets),
        input="trajectory",
        frames=frames,
    )


def tendon_case(path, config, scene=None):
    cfg = load_config(config or ROOT / "configs")
    frames = read_command_csv(
        path.read_bytes(), cfg["robot"].get("num_tendon", 6), cfg["actuation"]
    )
    assets = load_scene(scene.read_bytes()) if scene else ()
    return dict(
        version=1,
        model=cfg,
        scene=scene_data(assets),
        input="tendon_csv",
        frames=frames,
    )


def trajectory_frames(data, dt):
    if len(data) < 2 or data[0, 0] != 0:
        raise ValueError("Motor CSV needs at least two samples starting at zero")
    for i in range(1, math.ceil(data[-1, 0] / dt) + 1):
        t = i * dt
        yield t, interpolate_commands(data, t)


def rollout(case, *, device=None, final_only=False):
    """Yield one observation per physics frame, or just the final tip for scoring."""
    mode = case["input"]
    if case["version"] != 1 or mode not in (
        "motors",
        "tendons",
        "trajectory",
        "tendon_csv",
    ):
        raise ValueError("Unsupported twin replay")
    motors = mode in ("motors", "trajectory")
    cfg = case["model"]
    geometry = cfg["robot"].get("geometry_file")
    if geometry and geometry.startswith("/repo/numeric-rigidlink/"):
        local = ROOT / Path(geometry).relative_to("/repo/numeric-rigidlink")
        cfg = {**cfg, "robot": {**cfg["robot"], "geometry_file": str(local)}}
    if device:
        cfg = {**cfg, "solver": {**cfg["solver"], "device": device}}
    assets = load_scene(json.dumps(case["scene"], separators=(",", ":")))
    data = np.asarray(case["frames"], dtype=float)
    count = cfg["robot"].get("num_tendon", 6)
    if (
        data.ndim != 2
        or data.shape[1] != count + 1
        or not len(data)
        or not np.isfinite(data).all()
        or np.any(np.diff(data[:, 0]) <= 0)
    ):
        raise ValueError(
            "Expected increasing timestamps and one finite command per tendon"
        )
    settings = validate_settings(case["settings"]) if "settings" in case else None
    with wp.ScopedDevice(cfg["solver"]["device"]):
        robot = build_simulation(cfg, scene_objects=colliders(assets))
        if motors:
            if count != 6 or sorted(case["mapping"]) != list(range(6)) or not settings:
                raise ValueError(
                    "Motor replay requires six motors, mapping and settings"
                )
            plant = Plant(robot, settings["motor"], case["mapping"])
            if not final_only:
                cells = LoadCells(settings["load_cell"], settings["seed"])
                tick, previous = 0, np.zeros(6)
                measured = previous
        if settings and not final_only:
            camera = Mocap(robot, settings["mocap"], settings["seed"] + 1)
        frames = (
            trajectory_frames(data, robot.frame_dt)
            if mode in ("trajectory", "tendon_csv")
            else ((row[0], row[1:]) for row in data)
        )
        for stamp, values in frames:
            if not motors:
                robot.applied_tensions = values.copy()
                robot.advance_frame()
            else:
                loads = plant.advance(stamp, values)
            if final_only:
                continue
            sample = observation(robot, assets)
            if motors:
                while tick * cells.interval <= robot.sim_time + 1e-10:
                    # Between frames the last completed state is the only available reading.
                    time_s = tick * cells.interval
                    current = loads if time_s >= robot.sim_time - 1e-10 else previous
                    measured = cells.sample(time_s, current)
                    tick += 1
                previous = loads
                sample.update(
                    steps=list(values),
                    true_kgf=loads.tolist(),
                    measured_kgf=measured.tolist(),
                )
            if settings:
                camera.update(robot.sim_time)
                sample["markers"] = camera.latest
            yield sample
        if final_only:
            yield observation(robot, assets, tip_only=True)


def observation(robot, assets, tip_only=False):
    poses = robot.state_0.body_q.numpy()[robot.body_indices]
    if not np.isfinite(poses).all():
        raise RuntimeError(f"Non-finite pose at {robot.sim_time} s")
    result = dict(time_s=robot.sim_time, tip_m=robot.link_endpoints(poses)[-1].tolist())
    if not tip_only:
        force, pull = tendon_response(robot)
        points, normals = touching(robot, assets)
        result.update(
            links=poses.tolist(),
            tension_N=force.tolist(),
            pull_mm=pull.tolist(),
            contact_points_m=points.tolist(),
            contact_normals=normals.tolist(),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", type=Path, nargs="+", help="Replay JSON or command CSV files"
    )
    parser.add_argument(
        "--tendons", action="store_true", help="Read CSVs as tendon commands"
    )
    parser.add_argument("--settings", type=Path, help="Twin profile for motor CSVs")
    parser.add_argument("--scene", type=Path, help="Scene JSON for CSVs")
    parser.add_argument("--config", type=Path, help="Model override for CSVs")
    parser.add_argument("--device")
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--final-only", action="store_true", help="Only compute final tip position"
    )
    args = parser.parse_args()
    if any(p.suffix.lower() == ".csv" for p in args.cases) and not (
        args.settings or args.tendons
    ):
        parser.error("Use --settings for motor CSVs or --tendons for tendon CSVs")
    if args.settings and args.tendons:
        parser.error("--settings applies to motor CSVs only")
    if any(p.suffix.lower() != ".csv" for p in args.cases) and (
        args.scene or args.config or args.settings or args.tendons
    ):
        parser.error("Replay JSON already contains the scene, model and settings")
    args.output.mkdir(parents=True, exist_ok=False)
    for index, path in enumerate(args.cases):
        if path.suffix.lower() != ".csv":
            case = json.loads(path.read_text())
        elif args.tendons:
            case = tendon_case(path, args.config, args.scene)
        else:
            case = motor_case(path, args.settings, args.scene, args.config)
        dest = args.output / f"{index:04d}-{path.stem}.jsonl"
        with dest.open("x") as stream:
            for row in rollout(case, device=args.device, final_only=args.final_only):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(dest)


if __name__ == "__main__":
    main()
