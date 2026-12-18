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

### Constructors and rig settings

The signatures below describe the Python API. `Controller` is the object
returned by either factory.

```text
open_controller(
    config_path: str | Path | dict,
    step_bounds: Sequence[tuple[int, int]] | None = None,
    *,
    stream_gpio_port: int | None = None,
    max_force: float | None = None,
    max_rate: float | None = None,
    simulate: bool = False,
    motor: int | None = None,
    max_tightening_steps: int = 0,
    manual_motion: bool = False,
    skip_motor: int | None = None,
    allow_missing_sensors: bool = False,
) -> Controller

open_manual_controller(
    config_path: str | Path | dict,
    *,
    max_rate: float = 800,
    simulate: bool = False,
    motor: int | None = None,
) -> Controller

safety_limits(config: dict) -> tuple[float, float]
```

| Parameter | What to pass |
| --- | --- |
| `config_path` | A settings path such as `"pins.json"` from the checkout root, a `pathlib.Path`, or the decoded JSON dictionary. |
| `step_bounds` | Six integer `(low, high)` pairs in motor order, including disabled motors. Each pair must contain zero and satisfy `low < high`. For example, `[(-200, 500)] * 6` gives each motor the same session-relative range. `None` leaves travel uncapped up to the native counter range. |
| `stream_gpio_port` | Match the port used by `stream-gpio -p PORT`. Defaults to 5050 when omitted. It identifies the streamer's local Unix feedback socket and is the destination for UDP motor-rate telemetry. The controller does not listen on this port. The older `port=` keyword remains accepted for compatibility. |
| `max_force`, `max_rate` | Positive caps in kgf and steps/s. For `open_controller()`, `None` uses the rig limit from the settings. An explicit cap cannot exceed that limit. |
| `simulate` | `True` runs the controller and updates its step counters without opening or driving motor GPIO. Force and position modes still need a feedback source, such as the live streamer or a test socket. |
| `motor`, `skip_motor` | A zero-based index from 0 to 5. `motor` enables only that motor. `skip_motor` enables the other five. Supply at most one. |
| `max_tightening_steps` | A nonnegative count of cumulative tightening pulses per motor. Zero disables this cap. |
| `manual_motion` | `True` selects rate-based jogging with `manual_command()`, using caller-supplied step bounds if given. This mode runs without HX711 feedback or measured tension protection. Use `open_manual_controller()` for ordinary bench jogging. |
| `allow_missing_sensors` | `True` allows force control on channels with usable feedback while motion pauses on channels without it. |

`safety_limits()` accepts the decoded rig settings and returns
`(max_force_kgf, max_step_rate)`. Both keys must be present and have
finite, positive values.

### Force and position commands

```text
controller.command(
    targets: Sequence[float | None],
    force_mode: bool,
    ttl: float,
    gains: Sequence[float] | None = None,
    target_rates: Sequence[float] | None = None,
) -> None
```

**Pick what the target means.** The six entries in `targets` are indexed by
motor. For a controller opened with `motor=0`, these calls target the same
motor in different units:

```python
controller.command([0.2, None, None, None, None, None], force_mode=True, ttl=0.2)
controller.command([120, None, None, None, None, None], force_mode=False, ttl=0.2)
```

- With **`force_mode=True`**, `0.2` means hold 0.2 kgf. The PID changes
  the motor's step rate in response to the difference between target and
  measured tension. Targets run from zero up to the force limit, exclusive.
  Use `None` to clear an enabled motor's force target.
- With **`force_mode=False`**, `120` means move to pulse count +120 relative
  to where the controller session began. The controller drives toward that
  count while monitoring load-cell feedback. Each enabled motor needs an
  integer-valued target within its step bounds. In either mode, entries for
  disabled motors are ignored.

**Use `target_rates` for a planned force ramp.** It contains six finite rates
in kgf/s. For the illustrated ramp from 0.2 to 0.5 kgf over one second,
refresh motor 0's `targets[0]` with the current point on the ramp and pass
`target_rates=[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]` during the ramp. The rate
feeds the motor's `pid.kff` term. The caller still sends each target. For a
hold, omit `target_rates` or pass zeros. Position mode accepts no target rates.

![Illustrative force ramp and position target](docs/command-targets.svg)

**Refresh before `ttl` expires.** TTL is how long the current command remains
valid, in seconds. It must be greater than zero and at most 0.35. To hold a
target for one second, you can send it every 50 ms with `ttl=0.2`. Each
send renews the deadline. If refreshes stop, the last command expires and
the controller ends the session. The example below illustrates a 100 ms
refresh interval and a 200 ms TTL.

![Three command refreshes and the last command's expiration](docs/command-ttl.svg)

**Leave `gains` omitted for normal runs.** The controller loads `kp`, `ki`,
and `kd` from `pins.json` at startup. The optional three-item sequence
exists for [live single-motor tuning](../debug/README.md#pid-tuning-and-single-motor-jog).
It applies finite, nonnegative gains to the active controller without
saving them. Later commands without `gains` retain the active gains until
they are changed again or the session ends.

### Manual jog

```text
controller.manual_command(motor: int, rate: float, target: int | None = None) -> int
```

Pass an enabled motor index and a signed rate in steps/s within the
configured rate cap. A zero rate stops motion. The optional target is
an absolute pulse count within the current session. When omitted, motion
is governed by the jog command and configured bounds. The return value is
the motor's count at the time of the call. One motor jogs at a time, and an
active jog must be refreshed within 200 ms.

The illustration shows a jog at +100 steps/s from count 0 to count 50.
Refresh the same command while moving. The count levels off when the
controller reaches 50. The traces show the intended motion.

![Illustrative manual jog rate and stopping count](docs/manual-jog.svg)

### Status and shutdown

| Method | Return value and behavior |
| --- | --- |
| `ready() -> bool` | All enabled sensors have fresh feedback in normal force or position mode. Partial-sensor mode needs at least one fresh enabled sensor. Manual mode needs only an active controller. A controller fault can raise `RuntimeError`. |
| `status() -> list[tuple[float, int, float]]` | Six rows in motor order, each `(filtered_force_kgf, step_count, step_rate)`. Step rate is signed and in steps/s. |
| `pid_status() -> list[list[float]]` | Six rows in motor order, each `[filtered_force_kgf, step_rate, P, I, D, feedforward, bounded_rate, filtered_rate]`. Except for force, values are rates or rate contributions in steps/s. |
| `tightening_steps(motor: int) -> int` | Cumulative tightening pulses for motor index 0–5 in this session. |
| `stop() -> None` | Stop the workers and release resources. Open a new controller for another session. |

Invalid arguments raise `ValueError`. Controller faults, expired commands,
and unavailable feedback can raise `RuntimeError`. Use a `finally` block
to stop the controller even if a command fails.

### Typical force-control loop

This example shows the lifecycle for a one-second hold with motor GPIO
simulated. It still consumes live feedback, so run it on an idle Pi with
the streamer running and the live PID controller stopped. Run from the
checkout root.

```python
from time import monotonic, sleep

from control_core import open_controller

controller = open_controller("pins.json", motor=0, simulate=True)
try:
    startup_deadline = monotonic() + 5.0
    while not controller.ready():
        if monotonic() >= startup_deadline:
            raise TimeoutError("No fresh HX711 reading for motor 0")
        sleep(0.02)

    targets = [0.1, None, None, None, None, None]
    end = monotonic() + 1.0
    while monotonic() < end:
        controller.command(targets, force_mode=True, ttl=0.2)
        load_kgf, steps, rate = controller.status()[0]
        print(f"{load_kgf:.3f} kgf, {steps} steps, {rate:.1f} steps/s")
        sleep(0.05)
finally:
    controller.stop()
```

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
