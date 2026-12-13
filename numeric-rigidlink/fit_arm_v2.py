"""Fit arm-v2 CSV/JSON pairs with the case12 rotational law and population-parallel CMA."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path

import cma
import jax
import jax.numpy as j
import numpy as np

from fitting.arm_v2_data import load_run, MODEL_TO_BASE_YAW, NATIVE_TO_MODEL
from fitting.arm_v2_model import constants, inverse, log, product, rotate, simulate
from spirob.config import load_config, overdamped_parameters

ROOT = Path(__file__).resolve().parent
CASE12 = ROOT / "experiments/t5-steps26-mid/best-fitted.json"
# Log coordinates for positive constitutive parameters, linear for the six motor gains.
MATERIAL = [
    ("elasticity", "youngs_modulus_pa"),
    ("viscoelasticity", "branch_ratio"),
    ("viscoelasticity", "relaxation_time_s"),
    ("viscoelasticity", "second_branch_ratio"),
    ("viscoelasticity", "second_relaxation_time_s"),
    ("plasticity", "plastic_rate_s_inv"),
    ("plasticity", "yield_angle_deg"),
]


def candidate_config(base, x):
    cfg = deepcopy(base)
    for coordinate, (section, key) in zip(x, MATERIAL):
        scale = float(np.exp(coordinate))
        if key == "yield_angle_deg":
            a, b, twist = base[section][key]
            cfg[section][key] = [a * scale, b * scale, twist]
        else:
            cfg[section][key] *= scale
    cfg["mechanics"]["tendon_gains"] = list(map(float, x[len(MATERIAL) :]))
    return cfg


def score(c, run, scales, tip_terms):
    xyz, q = simulate(c, run["initial"], run["inputs"], run["indices"])
    position = xyz + rotate(q, run["offset"])
    orientation = product(q, run["mount"])
    displacement = j.sum(((position - run["pos"]) / scales[0]) ** 2, axis=-1)
    angle = log(product(inverse(orientation), run["ori"]))
    rotation = j.sum((angle / scales[1]) ** 2, axis=-1)
    errors = j.stack((displacement, rotation), axis=-1)
    return j.sum(errors * run["weights"] * tip_terms) / run["indices"].shape[0]


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT.parent / "data/calibration/arm-v2-spiral-and-load",
    )
    parser.add_argument("--include-repeats", action="store_true", help="Also replay repeats/round*/run*.csv independently")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--geometry",
        type=Path,
        help="Arm-v2 20-link geometry CSV; defaults to the case12 geometry",
    )
    parser.add_argument("--platform", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument(
        "--devices",
        type=int,
        nargs="+",
        default=[0, 1],
        help="Indices among visible devices on the selected platform",
    )
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--substeps-per-second", type=int, default=240)
    parser.add_argument(
        "--reduced-weight",
        type=float,
        default=0.25,
        help="Multiplier on squared orientation error",
    )
    parser.add_argument("--tip-position-weight", type=float, default=1.0)
    parser.add_argument("--tip-orientation-weight", type=float, default=1.0)
    parser.add_argument("--position-scale-mm", type=float, default=5.0)
    parser.add_argument("--orientation-scale-deg", type=float, default=5.0)
    parser.add_argument("--yaw-deg", type=float, default=np.degrees(MODEL_TO_BASE_YAW))
    args = parser.parse_args()
    if not (
        0 < args.reduced_weight < 1
        and args.generations >= 1
        and args.population >= 4
        and args.substeps_per_second > 0
        and args.seed > 0
        and all(
            np.isfinite(v) and v > 0
            for v in [args.position_scale_mm, args.orientation_scale_deg]
        )
        and np.isfinite(args.yaw_deg)
        and all(
            np.isfinite(v) and v >= 0
            for v in [args.tip_position_weight, args.tip_orientation_weight]
        )
    ):
        parser.error("Invalid search settings, loss scale or weight")
    if len(set(args.devices)) != len(args.devices) or args.population % len(
        args.devices
    ):
        parser.error(
            "Use distinct devices and a population divisible by the device count"
        )
    jax.config.update("jax_enable_x64", True)
    available = jax.local_devices(backend=args.platform)
    if any(i < 0 or i >= len(available) for i in args.devices):
        parser.error(f"Available {args.platform} devices: {available}")
    devices = [available[i] for i in args.devices]
    paths = sorted(args.data.glob("run*.csv"))
    if args.include_repeats:
        paths.extend(sorted(args.data.glob("repeats/round*/run*.csv")))
    if not paths:
        parser.error(f"No run*.csv in {args.data}")
    cfg = load_config(CASE12)
    cfg["run"] = {}
    if args.geometry:
        cfg["robot"]["geometry_file"] = str(args.geometry.resolve(strict=True))
    params = overdamped_parameters(cfg)
    runs = [
        load_run(
            p,
            params,
            args.reduced_weight,
            1 / args.substeps_per_second,
            np.radians(args.yaw_deg),
        )
        for p in paths
    ]
    scales = np.array([args.position_scale_mm, np.radians(args.orientation_scale_deg)])
    counts = {len(run["indices"]) for run in runs}
    if len(counts) != 1:
        parser.error("Use a single marker layout per fit")
    terms = np.ones((counts.pop(), 2))
    terms[-1] = [args.tip_position_weight, args.tip_orientation_weight]
    data = [[jax.device_put(r, d) for r in runs] for d in devices]
    evaluate = jax.jit(jax.vmap(score, in_axes=(0, None, None, None)))

    def batch(index, candidates):
        packed = [
            constants(overdamped_parameters(candidate_config(cfg, x)))
            for x in candidates
        ]
        c = jax.device_put(
            jax.tree.map(lambda *a: np.stack(a), *packed), devices[index]
        )
        with jax.default_device(devices[index]):
            values = [evaluate(c, r, scales, terms) for r in data[index]]
            return np.mean([np.asarray(v) for v in values], axis=0)

    args.output.mkdir(parents=True, exist_ok=True)
    if any(
        (args.output / f).exists()
        for f in ("settings.json", "history.jsonl", "best-config.json")
    ):
        parser.error("Output already contains a fit; choose a fresh directory")
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(
        geometry_used=cfg["robot"]["geometry_file"],
        runs=[str(p.relative_to(args.data)) for p in paths],
        station_indices=[r["indices"].tolist() for r in runs],
        native_to_model=NATIVE_TO_MODEL,
        devices_used=list(map(str, devices)),
        observation_loss="Mean squared position and SO(3) rotation errors, averaged over markers, phases and runs with pre-mask phase normalization.",
        material_log_scale_bounds=[-1.6, 1.6],
        model_order_gain_bounds=[0.5, 1.5],
        initial_state="Smooth two-axis bending profile reconstructed from the preload, initially relaxed; fixed marker mounts per run.",
    )
    save(args.output / "settings.json", settings)
    n = len(MATERIAL)
    x0 = np.r_[np.zeros(n), cfg["mechanics"]["tendon_gains"]]
    strategy = cma.CMAEvolutionStrategy(
        x0,
        0.18,
        dict(
            seed=args.seed,
            popsize=args.population,
            verbose=-9,
            bounds=[[-1.6] * n + [0.5] * 6, [1.6] * n + [1.5] * 6],
        ),
    )
    best = np.inf
    with (
        ThreadPoolExecutor(len(devices)) as pool,
        (args.output / "history.jsonl").open("x") as history,
    ):
        for generation in range(1, args.generations + 1):
            candidates = strategy.ask()
            chunks = np.array_split(candidates, len(devices))
            scores = np.concatenate(list(pool.map(batch, range(len(devices)), chunks)))
            valid = np.isfinite(scores)
            if not valid.any():
                raise RuntimeError("All candidate simulations diverged")
            scores = np.where(valid, scores, 1e30)
            strategy.tell(candidates, scores.tolist())
            i = int(np.argmin(scores))
            if scores[i] < best:
                best = float(scores[i])
                result = candidate_config(cfg, candidates[i])
                result["robot"]["geometry_file"] = os.path.relpath(
                    cfg["robot"]["geometry_file"], args.output
                )
                save(args.output / "best-config.json", result)
            record = dict(generation=generation, best_loss=best, scores=scores.tolist())
            history.write(json.dumps(record) + "\n")
            history.flush()
            print(f"Generation {generation}: best loss {best:.6g}", flush=True)
            if strategy.stop():
                break


if __name__ == "__main__":
    main()
