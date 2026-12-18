"""Native force and motion control for the Spirob Pi."""

import json
import math
import sys
from pathlib import Path


def safety_limits(config):
    """Read the required rig-wide force and step-rate limits."""
    try:
        force = float(config["max_force_kgf"])
        rate = float(config["max_step_rate"])
    except KeyError as error:
        raise ValueError(f"Missing rig safety limit: {error.args[0]}") from error
    if not all(math.isfinite(value) and value > 0 for value in (force, rate)):
        raise ValueError("Global force and step-rate limits must be finite and positive")
    return force, rate


def open_controller(*, step_bounds=None, port_stream_gpio=5050, motor=None,
                    skip_motor=None, allow_missing_sensors=False, tuning_deadband_g=None):
    """Open a force or position controller using the rig limits in pins.json."""
    return _open_trial_controller(
        step_bounds=step_bounds, port_stream_gpio=port_stream_gpio, motor=motor,
        skip_motor=skip_motor, allow_missing_sensors=allow_missing_sensors,
        tuning_deadband_g=tuning_deadband_g,
    )


def _open_trial_controller(*, step_bounds=None, port_stream_gpio=5050,
                           max_force=None, max_rate=None, max_tightening_steps=None,
                           motor=None, skip_motor=None, allow_missing_sensors=False,
                           tuning_deadband_g=None):
    config = json.loads(Path("pins.json").read_text())
    tightening_limit = config["max_tightening_steps"]
    if max_tightening_steps is not None:
        if max_tightening_steps < 0:
            raise ValueError("Trial tightening cap must be nonnegative")
        if max_tightening_steps > 0:
            tightening_limit = (min(tightening_limit, max_tightening_steps)
                                if tightening_limit else max_tightening_steps)
    return _open_controller(
        config, step_bounds, port_stream_gpio=port_stream_gpio,
        max_force=max_force, max_rate=max_rate, motor=motor,
        max_tightening_steps=tightening_limit, skip_motor=skip_motor,
        allow_missing_sensors=allow_missing_sensors, tuning_deadband_g=tuning_deadband_g,
    )


def _open_controller(config, step_bounds=None, *, port_stream_gpio=5050,
                     max_force=None, max_rate=None, motor=None, max_tightening_steps=0,
                     skip_motor=None, allow_missing_sensors=False, manual_motion=False,
                     simulate=False, tuning_deadband_g=None):
    from ._native import Controller

    force_limit, rate_limit = safety_limits(config)
    max_force = force_limit if max_force is None else max_force
    max_rate = rate_limit if max_rate is None else max_rate
    if not (0 < max_force <= force_limit and 0 < max_rate <= rate_limit):
        raise ValueError("Requested force and step-rate limits must be positive and within global limits")
    motors = config["motors"]
    if step_bounds is None:
        step_bounds = [(-sys.maxsize - 1, sys.maxsize)] * 6
    if [motor["motor"] for motor in motors] != list(range(6)) or len(step_bounds) != 6:
        raise ValueError("Expected motors 0 through 5 and six step ranges")
    return Controller(
        [
            (motor["pul"], motor["dir"], *(motor["pid"][key] for key in ("kp", "ki", "kd")), *bounds)
            for motor, bounds in zip(motors, step_bounds)
        ],
        port_stream_gpio, max_force, max_rate,
        config["pid_deadband_g"] if tuning_deadband_g is None else tuning_deadband_g,
        config.get("pid_filter_alpha", 0.4), simulate,
        -1 if motor is None else motor, max_tightening_steps, manual_motion,
        -1 if skip_motor is None else skip_motor,
        config.get("pid_max_acceleration_steps_s2", 0),
        [motor["pid"].get("kff", 0) for motor in motors],
        config.get("pid_output_filter_ms", 0), allow_missing_sensors,
    )


def open_manual_controller(*, motor=None):
    """Open a bench controller using the rig step-rate limit in pins.json."""
    return _open_manual_controller(motor=motor)


def _open_manual_controller(*, max_rate=None, motor=None):
    # The bench tools have no calibrated arm reference. These are counter bounds.
    bounds = [(-2**31, 2**31 - 1)] * 6
    config = json.loads(Path("pins.json").read_text())
    return _open_controller(config, bounds, max_rate=max_rate, motor=motor,
                            max_tightening_steps=config["max_tightening_steps"], manual_motion=True)
