# Spirob control core

![Library](https://img.shields.io/badge/Library-0F766E?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![Raspberry Pi](https://img.shields.io/badge/Raspberry_Pi-475569?style=flat-square)

**Live force feedback from** [`stream-gpio`](../stream-gpio/README.md)<br>
**Used by** [`experiment-runner`](../experiment-runner/README.md) · [`debug`](../debug/README.md) · [`debug-board`](../debug-board/README.md)

C++ force and displacement control for the Raspberry Pi 4, exposed to Python
through pybind11. The experiment runner sends targets and logs telemetry. Six
native workers calculate motor commands and generate STEP/DIR edges.

`control_core` drives the motor STEP and DIR pins. It reads their assignments
(`pul`, `dir`), PID settings, and force and step-rate limits from
[`pins.json`](../pins.json). The Linux HX711 driver reads the sensors, and
`stream-gpio` uses the HX711 pin mapping and calibration from the same file
to send calibrated load readings to `control_core`. The receiver hands each reading
to its motor worker without waiting for an acknowledgement. A second unread
conversion for the same motor triggers a feedback-overrun fault.

From the repository root, install into the experiment environment:

```sh
make install
```

Source installation needs a C++17 compiler. Use `uv build control_core --wheel`
to build a wheel for the Pi's architecture and Python version.

## Quick start: simulated jog

Run from the repository root with the environment created by `make install`
(`.venv/bin/python`). The example advances motor
0's simulated step counter and reads it through the same API used on the Pi.

```python
from time import sleep

from control_core import open_manual_controller

controller = open_manual_controller("pins.json", max_rate=100, motor=0, simulate=True)
try:
    controller.manual_command(0, rate=100, target=5)
    sleep(0.1)
    print(controller.status()[0][1])  # Session-relative step count
finally:
    controller.stop()
```

For a live force-control loop, see [`debug/PID_multi.py`](../debug/PID_multi.py).
For position commands and experiment integration, see the
[experiment runner](../experiment-runner/README.md).

## Configuration on the Pi

Keep one live rig configuration in [`pins.json`](../pins.json) at the root
of the Pi checkout. `make setup-pi` installs the software and services.
The launchers use the checkout's pin map in place. The experiment service
runs from the repo root, and the streamer locates the file relative to
its executable.

If you install `control_core` from a wheel, pass the absolute path to the
rig's existing `pins.json` when opening a controller. The wheel contains
the library. Keep the live pin map with the rig so the controller and
streamer use the same settings.

For a load calibration change, edit `pins.json` and restart the streamer.
For an HX711 pin change, also update and reinstall the
[device-tree overlay](../stream-gpio/spirob-hx711.dts), then reboot when
the rig is idle.

## Choose a control mode

Both helpers return the same native controller type. The helper you choose
determines which motion command to use and whether the controller requires
load-cell feedback.

| Open with | Motion command | HX711 feedback |
| --- | --- | --- |
| `open_controller()` | `command(..., force_mode=True, ttl=...)` for a tension target in kgf, or `command(..., force_mode=False, ttl=...)` for a session-relative STEP pulse target. | Required in both modes. In position mode, the pulse count determines when the move completes and the load reading enforces the force limit. |
| `open_manual_controller()` | `manual_command(motor, rate, target=None)` for a signed jog rate and optional session-relative stopping count. | Runs without HX711 feedback or measured tension protection. |

Both modes support `ready()`, `status()`, and `stop()`. Step counts track
commanded pulses from the start of the session.

Force and position control both require the Pi streamer running under the
same user as the controller. It sends calibrated HX711 conversions over a
local Unix socket. Use one controller at a time and stop it in a
`finally` block so it releases the GPIO and feedback connection.

## Python API

Import the public helpers from `control_core`.

### Open a controller

```text
open_controller(
    config_path, step_bounds=None, *, port=5050, max_force=None, max_rate=None,
    simulate=False, motor=None, max_tightening_steps=0, manual_motion=False,
    skip_motor=None, allow_missing_sensors=False,
)
open_manual_controller(config_path, *, max_rate=800, simulate=False, motor=None)
safety_limits(config)
```

- `config_path` accepts a path to a settings file or a loaded settings dict.
  Start with the repository's [`pins.json`](../pins.json).
- `step_bounds=None` leaves session-relative travel uncapped up to the native
  counter range. To cap travel, supply six `(low, high)` pairs in motor order,
  including disabled channels. Each range must contain zero and have
  `low < high`. The force, rate, and command-expiry checks still apply.
- `port` selects the feedback socket and must match the streamer's port.
- `max_force` (kgf) and `max_rate` (steps/s) default to the configured
  limits. Overrides must be positive and at or below those limits.
  `safety_limits(config)` returns the pair `(max_force_kgf, max_step_rate)`
  and validates both values. Both keys must be present in the supplied rig
  settings. The repository launchers use the limits in root `pins.json` as
  ceilings. Per-run caps can only reduce those limits.
- `motor` selects one motor and `skip_motor` excludes one. Both use indices
  0–5 and are mutually exclusive. By default all six are enabled.
- `max_tightening_steps` caps cumulative tightening pulses per motor.
  Zero disables this cap.
- `simulate=True` bypasses physical motor GPIO. Force and position modes
  still require a feedback source. `manual_motion=True` selects jog mode
  with caller-supplied bounds. The manual helper supplies broad step-counter
  bounds for bench use. Set an explicit stopping position for a bounded jog.
- `allow_missing_sensors=True` enables partial-sensor operation in force
  mode. Motion pauses on channels without usable feedback.

### Send commands and read status

| Method | Behavior |
| --- | --- |
| `ready()` | Check that enabled sensors have fresh data. In partial-sensor mode, one fresh enabled sensor is enough. In manual mode, readiness requires only an active controller. |
| `command(targets, force_mode, ttl, gains=None, target_rates=None)` | Send six targets in motor order. Use `force_mode=True` for tension targets from zero up to the force limit, exclusive. Use `None` to disable a channel's force target. For position control, pass integer counts within the step bounds for each enabled motor. |
| `manual_command(motor, rate, target=None)` | In jog mode, move one motor at a signed rate in steps/s toward an optional absolute session count. Returns the current count. A zero rate stops motion. |
| `status()` | Return six `(filtered_force_kgf, step_count, step_rate)` tuples in motor order. |
| `pid_status()` | Return six tuples in the order `(filtered_force_kgf, step_rate, P, I, D, feedforward, bounded_rate, filtered_rate)`. |
| `tightening_steps(motor)` | Return the cumulative tightening pulses for one motor in this session. |
| `stop()` | Stop the workers and release resources. Open a new controller for another session. |

Wait for `ready()` with a startup timeout before the first force or position
command. Set `ttl` in seconds, greater than zero and at most 0.35, and refresh
commands before they expire. An active jog needs a refresh within 200 ms.
When selecting a single motor in force mode, `gains=(kp, ki, kd)` overrides
its gains. Optional `target_rates` contains six force-target slopes in kgf/s
for feedforward.

The controller pauses a channel after 250 ms without usable feedback or
after an invalid conversion. Recovery from an invalid conversion takes two
valid samples. By default, one second without usable feedback ends the
session. A force-limit fault or expired command also ends the session.

## PID settings

Set per-motor `pid.kp`, `pid.ki`, `pid.kd`, and optional `pid.kff` in
`pins.json`. Shared settings include the force deadband in grams
(`pid_deadband_g`), force smoothing (`pid_filter_alpha`), output filter
time constant in milliseconds (`pid_output_filter_ms`), and maximum
step-rate acceleration in steps/s² (`pid_max_acceleration_steps_s2`).
Set the output filter or acceleration limit to zero to disable it.
Feedforward defaults to zero unless gain and target slope are supplied.

Run the simulated GPIO checks after installation:

```sh
python -m unittest discover -s control_core/tests
```
