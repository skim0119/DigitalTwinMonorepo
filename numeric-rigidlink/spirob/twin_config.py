"""Validate configurable measurement and actuator behavior."""

import configparser
import json
import math
from pathlib import Path


def load_settings(path):
    return validate_settings(json.loads(Path(path).read_text()))


def validate_settings(settings):
    motor, load, mocap = (settings[name] for name in ("motor", "load_cell", "mocap"))
    if type(settings["seed"]) is not int or settings["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for obj, keys in (
        (motor, ("command_delay_s", "backlash_steps")),
        (load, ("latency_s", "noise_std_kgf")),
        (
            mocap,
            (
                "latency_s",
                "jitter_std_s",
                "position_noise_std_m",
                "orientation_noise_std_deg",
            ),
        ),
    ):
        if any(not math.isfinite(obj[key]) or obj[key] < 0 for key in keys):
            raise ValueError(
                "Delays, noise and backlash must be finite and nonnegative"
            )
    for obj, keys in (
        (motor, ("steps_per_mm", "force_kgf_per_step")),
        (load, ("rate_hz",)),
        (mocap, ("rate_hz",)),
    ):
        if any(not math.isfinite(obj[key]) or obj[key] <= 0 for key in keys):
            raise ValueError("Rates and actuator scales must be positive and finite")
    if not 0 <= mocap["dropout_probability"] < 1:
        raise ValueError("dropout_probability must be in [0, 1)")
    for values, length in (
        (load["bias_kgf"], 6),
        (mocap["translation_m"], 3),
        (mocap["rotation_xyzw"], 4),
    ):
        if len(values) != length or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid vector in twin settings")
    if sum(x * x for x in mocap["rotation_xyzw"]) < 1e-12:
        raise ValueError("Mocap rotation must be nonzero")
    markers = mocap["markers"]
    if not {"arm_base", "arm_tip"} <= markers.keys() or any(
        not isinstance(name, str) or type(index) is not int
        for name, index in markers.items()
    ):
        raise ValueError(
            "markers must map names, including arm_base and arm_tip, to link indices"
        )
    return settings


def motor_mapping(config_path):
    config = configparser.ConfigParser()
    with Path(config_path).open() as stream:
        config.read_file(stream)
    mapping = tuple(map(int, config["actuation"]["motors"].split(",")))
    if sorted(mapping) != list(range(6)):
        raise ValueError("Experiment mapping must list motors 0 through 5 once")
    return mapping


def model_path(value):
    """Resolve a profile's host or Docker path against the numerical project."""
    numeric = Path(__file__).resolve().parents[1]
    model = Path(value).expanduser()
    if str(model).startswith("/repo/numeric-rigidlink/"):
        model = numeric / str(model)[len("/repo/numeric-rigidlink/") :]
    elif not model.is_absolute():
        if model.parts and model.parts[0] == "numeric-rigidlink":
            model = numeric.parent / model
        else:
            model = numeric / model
    model = model.resolve()
    if not model.is_relative_to(numeric.resolve()):
        raise ValueError("The model configuration must be inside numeric-rigidlink")
    config_file = model / "default.json" if model.is_dir() else model
    if not config_file.is_file():
        raise ValueError(f"Model configuration does not exist: {model}")
    return model
