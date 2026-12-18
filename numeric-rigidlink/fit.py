"""Fit Newton force models to measured cycles or arm-v2 recording pairs."""

from pathlib import Path

import click
import numpy as np

from fitting.arm_v2_data import MODEL_TO_BASE_YAW
from fitting.observations import load_trials
from fitting.search import optimize
from spirob.config import load_config, validate_runtime
from spirob.paths import CONFIGS


@click.command()
@click.option(
    "--config",
    type=click.Path(exists=True, path_type=Path),
    default=CONFIGS / "maxwell.json",
)
@click.option("--constitutive", type=click.Choice(["linear", "maxwell", "fractional"]))
@click.option(
    "--input",
    "--data",
    "data",
    multiple=True,
    type=click.Path(exists=True, path_type=Path),
)
@click.option("--output", type=click.Path(path_type=Path))
@click.option(
    "--device",
    "devices",
    multiple=True,
    help="Repeat once per GPU, e.g. --device cuda:0 --device cuda:1",
)
@click.option("--substeps", type=click.IntRange(min=1))
@click.option("--joint-damping", type=click.FloatRange(min=0))
@click.option(
    "--annealing-rate", "velocity_annealing_rate_s_inv", type=click.FloatRange(min=0)
)
@click.option("--duration", type=click.FloatRange(min=0, min_open=True))
@click.option("--generations", type=click.IntRange(min=1))
@click.option("--population", type=click.IntRange(min=4))
@click.option("--seed", type=click.IntRange(min=1))
@click.option("--reduced-weight", type=click.FloatRange(min=0, max=1), default=0.25)
@click.option("--include-repeats", is_flag=True)
@click.option("--yaw-deg", type=float, default=float(np.degrees(MODEL_TO_BASE_YAW)))
@click.option("--tip-position-weight", type=click.FloatRange(min=0), default=1.0)
@click.option("--tip-orientation-weight", type=click.FloatRange(min=0), default=1.0)
@click.option(
    "--position-scale-mm", type=click.FloatRange(min=0, min_open=True), default=5.0
)
@click.option(
    "--orientation-scale-deg", type=click.FloatRange(min=0, min_open=True), default=5.0
)
def main(config, data, output, devices, constitutive, **settings):
    try:
        cfg = load_config(config)
        if cfg["actuation"].get("mode") == "routed":
            raise ValueError("Fitting requires force commands")
        if constitutive and constitutive != cfg["viscoelasticity"]["model"]:
            cfg["viscoelasticity"] = dict(model=constitutive)
        if not data or not output:
            raise ValueError("Specify --input and --output")
        devices = list(devices or [cfg["solver"]["device"]])
        cfg["solver"]["device"] = devices[0]
        for k in ["substeps", "joint_damping", "velocity_annealing_rate_s_inv"]:
            if settings[k] is not None:
                cfg["solver"][k] = settings[k]
            settings[k] = cfg["solver"].get(k)
        for k, v in [("generations", 20), ("population", 16), ("seed", 12)]:
            settings[k] = settings[k] or cfg["fit"].get(k, v)
        validate_runtime(cfg)
        trials = [
            trial
            for source in data
            for trial in load_trials(
                source,
                cfg,
                settings["duration"],
                settings["reduced_weight"],
                np.radians(settings["yaw_deg"]),
                settings["include_repeats"],
            )
        ]
        settings.update(
            data=[str(f.resolve()) for f in data],
            devices=devices,
            recordings=[r["name"] for r in trials],
            clipped_load_values=[r["clipped"] for r in trials],
        )
        optimize(cfg, trials, devices, output, settings)
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as e:
        raise click.ClickException(str(e)) from e


if __name__ == "__main__":
    main()
