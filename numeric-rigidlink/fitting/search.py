"""CMA runs on the host. All candidates and trials advance in Newton worlds."""

import json
from copy import deepcopy
from datetime import datetime, timezone

import numpy as np

from fitting.batch import Batch
from spirob.config import save_config


def decode(base, x):
    cfg = deepcopy(base)
    e = cfg["elasticity"]
    mat = cfg["viscoelasticity"]
    p = cfg["plasticity"]
    m = cfg["mechanics"]
    e["youngs_modulus_pa"] = float(x[0])
    offset = 1
    if mat["model"] == "maxwell":
        n = len(mat["branch_stiffness"])
        mat["branch_stiffness"] = list(map(float, x[1 : 2 * n + 1 : 2]))
        mat["relaxation_time"] = list(map(float, x[2 : 2 * n + 1 : 2]))
        offset += 2 * n
    elif mat["model"] == "fractional":
        mat["coefficient"], mat["alpha"] = map(float, x[1:3])
        offset += 2
    if p.get("model") == "angular":
        rate, bend = map(float, x[offset : offset + 2])
        a, b, twist = p["yield_angle_deg"]
        p["plastic_rate_s_inv"] = rate
        p["yield_angle_deg"] = [bend, bend * b / a, twist]
        offset += 2
    if "tendon_gains" in m:
        m["tendon_gains"] = list(map(float, x[offset:]))
    return cfg


def search_space(cfg):
    mat = cfg["viscoelasticity"]
    p = cfg["plasticity"]
    m = cfg["mechanics"]
    params = [(cfg["elasticity"].get("youngs_modulus_pa", 1e6), 1e4, 1e8)]
    if mat["model"] == "maxwell":
        for k, t in zip(mat["branch_stiffness"], mat["relaxation_time"], strict=True):
            params.extend([(k, 1.0, 1e8), (t, 0.001, 200.0)])
    if mat["model"] == "fractional":
        params.extend([(mat["coefficient"], 1.0e-6, 1e8), (mat["alpha"], 0.01, 0.99)])
    if p.get("model") == "angular":
        params.extend(
            [
                (p["plastic_rate_s_inv"], 0.0001, 100.0),
                (p["yield_angle_deg"][0], 0.1, 85.0),
            ]
        )
        m.setdefault("tendon_gains", [1.0] * 6)
    if "tendon_gains" in m:
        params.extend((v, 0.01, 3.0) for v in m["tendon_gains"])
    initial, lower, upper = np.array(params).T
    options = cfg["fit"]
    initial = np.asarray(options.get("initial", initial), float)
    bounds = np.asarray(options.get("bounds", np.column_stack((lower, upper))), float)
    if (
        bounds.shape != (len(params), 2)
        or initial.shape != (len(params),)
        or not np.isfinite(bounds).all()
        or not np.all(
            (0 < bounds[:, 0])
            & (bounds[:, 0] < bounds[:, 1])
            & (bounds[:, 0] <= initial)
            & (initial <= bounds[:, 1])
        )
    ):
        raise ValueError(
            "Expected one positive initial value and [lower, upper] per fit parameter"
        )
    return np.log(initial), np.log(bounds.T)


def optimize(cfg, trials, devices, output, settings):
    import cma

    population = settings["population"]
    if population < 4 or settings["generations"] < 1:
        raise ValueError("CMA needs at least four candidates and one generation")
    if population % len(devices) or len(set(devices)) != len(devices):
        raise ValueError(
            "Use distinct devices and a population divisible by the device count"
        )
    per_device = population // len(devices)
    x0, bounds = search_space(cfg)
    batches = []
    for device in devices:
        local = deepcopy(cfg)
        local["solver"]["device"] = device
        batches.append(Batch(local, trials, per_device))
    search = cma.CMAEvolutionStrategy(
        x0,
        0.2,
        dict(
            seed=settings["seed"],
            popsize=population,
            bounds=bounds.tolist(),
            verbose=-9,
        ),
    )
    scales = np.array(
        [settings["position_scale_mm"], np.radians(settings["orientation_scale_deg"])]
    )
    tip_weights = np.array(
        [settings["tip_position_weight"], settings["tip_orientation_weight"]]
    )
    output.mkdir(parents=True, exist_ok=True)
    with (output / "settings.json").open("x") as f:
        json.dump(settings, f, indent=2, allow_nan=False)
    save_config(output / "initial-config.json", cfg)
    best = np.inf
    with (output / "history.jsonl").open("x") as log:
        for gen in range(settings["generations"]):
            points = search.ask()
            candidates = [decode(cfg, np.exp(x)) for x in points]
            for i, batch in enumerate(batches):
                batch.launch(candidates[i * per_device : (i + 1) * per_device])
            errors = np.concatenate([b.result() for b in batches])
            for j, r in enumerate(trials):
                markers = len(r["indices"])
                errors[:, j, markers - 1] *= tip_weights
                errors[:, j] /= markers
            scores = (errors / scales**2).sum(axis=(2, 3)).mean(axis=1)
            if not np.isfinite(scores).any():
                raise ValueError(
                    "All candidates diverged. Check parameters and substeps"
                )
            scores[~np.isfinite(scores)] = 1.0e30
            search.tell(points, scores.tolist())
            idx = int(np.argmin(scores))
            if scores[idx] < best:
                best = float(scores[idx])
                chosen = candidates[idx]
                chosen["fit"].update(
                    status="newton_fit",
                    fitted_on=datetime.now(timezone.utc).date().isoformat(),
                    training_loss=best,
                    generation=gen + 1,
                )
                tmp = output / "best-config.tmp"
                save_config(tmp, chosen)
                tmp.replace(output / "best-config.json")
            print(f"Generation {gen + 1}  best loss {best:.7g}", flush=True)
            print(
                json.dumps(
                    dict(
                        generation=gen + 1,
                        parameters=np.exp(points).tolist(),
                        loss=scores.tolist(),
                    ),
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
            if search.stop():
                break
