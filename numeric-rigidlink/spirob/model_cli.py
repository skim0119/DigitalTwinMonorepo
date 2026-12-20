"""Shared model overrides for the numerical runner and standalone viewer."""

from pathlib import Path

import click

from spirob.config import load_config, validate_runtime
from spirob.paths import CONFIGS


def model_options(command):
    options = (
        click.option(
            "--config",
            type=click.Path(exists=True, path_type=Path),
            default=CONFIGS,
            show_default=True,
            help="Newton configuration, or directory containing default.json.",
        ),
        click.option(
            "--fixture", type=click.Choice(["none", "post"]), help="Routed XPBD scene."
        ),
        click.option(
            "--tip-shape",
            type=click.Choice(["procedural", "flat", "round"]),
            help="Routed terminal link visual.",
        ),
        click.option(
            "-C",
            "--constitutive",
            type=click.Choice(["linear", "maxwell", "fractional"]),
        ),
        click.option("--plasticity", type=click.Choice(["none", "angular"])),
        click.option("--device", type=str),
        click.option("--substeps", type=click.IntRange(min=1)),
        click.option(
            "--velocity-annealing-rate-s-inv",
            "--annealing-rate",
            type=click.FloatRange(min=0),
        ),
        click.option("--joint-damping", type=click.FloatRange(min=0)),
        click.option("--num-tendon", type=click.IntRange(min=1)),
        click.option("--ramp-time", type=click.FloatRange(min=0)),
        click.option("--twist-stiffness", type=click.FloatRange(min=0)),
        click.option(
            "--equilibrium-stiffness", type=click.FloatRange(min=0, min_open=True)
        ),
        click.option("--branch-stiffness", type=float, multiple=True),
        click.option("--relaxation-time", type=float, multiple=True),
        click.option("--fractional-coefficient", type=click.FloatRange(min=0)),
        click.option(
            "--alpha",
            type=click.FloatRange(min=0, max=1, min_open=True, max_open=True),
        ),
        click.option("--history-seconds", type=click.FloatRange(min=0, min_open=True)),
    )
    for option in reversed(options):
        command = option(command)
    return command


def resolve_model(
    fixture,
    tip_shape,
    config,
    constitutive,
    plasticity,
    device,
    substeps,
    velocity_annealing_rate_s_inv,
    joint_damping,
    num_tendon,
    ramp_time,
    twist_stiffness,
    equilibrium_stiffness,
    branch_stiffness,
    relaxation_time,
    fractional_coefficient,
    alpha,
    history_seconds,
):
    cfg = load_config(config)
    if constitutive and constitutive != cfg["viscoelasticity"]["model"]:
        cfg["viscoelasticity"] = {}
    for section, key, value in (
        ("solver", "device", device),
        ("solver", "substeps", substeps),
        ("solver", "velocity_annealing_rate_s_inv", velocity_annealing_rate_s_inv),
        ("solver", "joint_damping", joint_damping),
        ("robot", "num_tendon", num_tendon),
        ("robot", "ramp_time", ramp_time),
        ("mechanics", "twist_stiffness", twist_stiffness),
        ("elasticity", "youngs_modulus_pa", equilibrium_stiffness),
        ("viscoelasticity", "model", constitutive),
        ("plasticity", "model", plasticity),
        (
            "viscoelasticity",
            "branch_stiffness",
            list(branch_stiffness) if branch_stiffness else None,
        ),
        (
            "viscoelasticity",
            "relaxation_time",
            list(relaxation_time) if relaxation_time else None,
        ),
        ("viscoelasticity", "coefficient", fractional_coefficient),
        ("viscoelasticity", "alpha", alpha),
        ("viscoelasticity", "history_seconds", history_seconds),
    ):
        if value is not None:
            cfg[section][key] = value
    if fixture is not None or tip_shape is not None:
        actuator = cfg.setdefault("actuation", {})
        if fixture is not None:
            actuator["fixture"] = fixture
        if tip_shape is not None:
            actuator["tip_shape"] = tip_shape
    validate_runtime(cfg)
    return cfg
