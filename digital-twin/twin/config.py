"""Validate configurable measurement and actuator behavior."""
import json
import math
from pathlib import Path


def load_settings(path):
    settings = json.loads(Path(path).read_text())
    motor, load, mocap = (settings[name] for name in ("motor", "load_cell", "mocap"))
    if type(settings["seed"]) is not int or settings["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    for obj, keys in (
        (motor, ("command_delay_s", "backlash_steps")),
        (load, ("latency_s", "noise_std_kgf")),
        (mocap, ("latency_s", "jitter_std_s", "position_noise_std_m", "orientation_noise_std_deg")),
    ):
        if any(not math.isfinite(obj[key]) or obj[key] < 0 for key in keys):
            raise ValueError("Delays, noise and backlash must be finite and nonnegative")
    for obj, keys in ((motor, ("steps_per_mm", "force_kgf_per_step")),
                      (load, ("rate_hz",)), (mocap, ("rate_hz",))):
        if any(not math.isfinite(obj[key]) or obj[key] <= 0 for key in keys):
            raise ValueError("Rates and actuator scales must be positive and finite")
    if not 0 <= mocap["dropout_probability"] < 1:
        raise ValueError("dropout_probability must be in [0, 1)")
    for values, length in ((load["bias_kgf"], 6), (mocap["translation_m"], 3),
                           (mocap["rotation_xyzw"], 4)):
        if len(values) != length or not all(math.isfinite(x) for x in values):
            raise ValueError("Invalid vector in twin settings")
    if sum(x * x for x in mocap["rotation_xyzw"]) < 1e-12:
        raise ValueError("Mocap rotation must be nonzero")
    markers = mocap["markers"]
    if not {"arm_base", "arm_tip"} <= markers.keys() or any(
        not isinstance(name, str) or type(index) is not int for name, index in markers.items()
    ):
        raise ValueError("markers must map names, including arm_base and arm_tip, to link indices")
    return settings
