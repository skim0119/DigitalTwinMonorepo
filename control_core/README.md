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

## Usage examples

For a live force-control loop, see [`debug/PID_multi.py`](../debug/PID_multi.py).
For experiment integration, see the
[experiment runner](../experiment-runner/README.md).

## Configuration on the Pi

Keep one live rig configuration in [`pins.json`](../pins.json) at the root
of the Pi checkout. `make setup-pi` installs the software and services.
The launchers use the checkout's pin map in place. The experiment service
runs from the repo root, and the streamer locates the file relative to
its executable.

Run callers from the rig checkout root, including when `control_core`
is installed from a wheel. The public factories read `pins.json` from the
working directory.

For a load calibration change, edit `pins.json` and restart the streamer.
For an HX711 pin change, also update and reinstall the
[device-tree overlay](../stream-gpio/spirob-hx711.dts), then reboot when
the rig is idle.

## Choose a control mode

Both helpers return the same native controller type.

| Open with | Control mode and feedback |
| --- | --- |
| `open_controller()` | Force control with HX711 feedback for tension protection. |
| `open_manual_controller()` | Manual jog without HX711 feedback or measured tension protection. |

Both modes support `ready()`, `status()`, and `stop()`. The step count starts
at zero when the controller opens and tracks commanded pulses. Calling
`ready()` checks readiness without changing the step count or its reference.

Force control requires the Pi streamer running under the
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
    *,
    step_bounds: Sequence[tuple[int, int]] | None = None,
    port_stream_gpio: int = 5050,
    motor: int | None = None,
    skip_motor: int | None = None,
    allow_missing_sensors: bool = False,
    tuning_deadband_g: float | None = None,
) -> Controller

open_manual_controller(
    *,
    motor: int | None = None,
) -> Controller

```

| Parameter | What to pass |
| --- | --- |
| `step_bounds` | Six integer `(low, high)` pairs in motor order, including disabled motors. Each pair must contain zero and satisfy `low < high`. For example, `[(-200, 500)] * 6` gives each motor the same session-relative range. `None` leaves travel uncapped up to the native counter range. |
| `port_stream_gpio` | Match the port used by `stream-gpio -p PORT`. Defaults to 5050 when omitted. It identifies the streamer's local Unix feedback socket and is the destination for UDP motor-rate telemetry. The controller does not listen on this port. |
| `motor`, `skip_motor` | A zero-based index from 0 to 5. `motor` enables only that motor. `skip_motor` enables the other five. Supply at most one. |
| `allow_missing_sensors` | `True` allows force control on channels with usable feedback while motion pauses on channels without it. |
| `tuning_deadband_g` | Optional trial-only override of the PID force deadband in grams. With the default `None`, the controller reads `pid_deadband_g` from `pins.json`. |

The factories read the rig force ceiling, step-rate limit, and cumulative
tightening cap from `pins.json`. A zero `max_tightening_steps` disables the
cumulative cap in the controller. Homing and force-only experiments currently
require a positive cap. The repository's trial tools can apply stricter limits
for an individual run.

### Force commands

```text
controller.command(
    targets: Sequence[float | None],
    *,
    command_timeout_s: float,
    gains: Sequence[float] | None = None,
    target_rates: Sequence[float] | None = None,
) -> None
```

`targets` contains six tension targets in kgf, in motor order. Each target
must be at least zero and below the force limit. Use `None` to clear a
motor's target. Disabled motor entries are ignored. For example, to hold
motor 0 at 0.2 kgf while leaving the other five without targets:

```python
controller.command([0.2, None, None, None, None, None], command_timeout_s=0.2)
```

**Use `target_rates` for a planned force ramp.** It contains six finite rates
in kgf/s. For the illustrated ramp from 0.2 to 0.5 kgf over one second,
refresh motor 0's `targets[0]` with the current point on the ramp and pass
`target_rates=[0.3, 0.0, 0.0, 0.0, 0.0, 0.0]` during the ramp. The rate
feeds the motor's `pid.kff` term. The caller still sends each target. For a
hold, omit `target_rates` or pass zeros.

![Illustrative force ramp](docs/command-targets.svg)

**Command refresh timeout.** `command_timeout_s` sets how long the controller
waits for the next command, in seconds. It must be greater than zero and at most 0.35. To hold a
target for one second, you can send it every 50 ms with `command_timeout_s=0.2`. Each
send renews the deadline. If refreshes stop, the last command expires and
the controller ends the session. The example below illustrates a 100 ms
refresh interval with `command_timeout_s=0.2` (200 ms).

![Three command refreshes and the last command's expiration](docs/command-refresh-timeout.svg)

**Leave `gains` omitted for normal runs.** The controller loads `kp`, `ki`,
and `kd` from `pins.json` at startup. The optional three-item sequence
exists for [live single-motor tuning](../debug/README.md#pid-tuning-and-single-motor-jog).
It applies finite, nonnegative gains to the active controller without
saving them. Later commands without `gains` retain the active gains until
they are changed again or the session ends.

### Manual jog

Xbox and live board jogs use `manual_max_tightening_steps` in `pins.json`.
Zero disables the cumulative tightening cap. Older configs without this key
retain their shared cap. Manual mode has no HX711 overload protection or
calibrated travel limits. A refreshed jog can continue while held.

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
| `ready() -> bool` | All enabled sensors have fresh feedback in normal force mode. Partial-sensor mode needs at least one fresh enabled sensor. Manual mode needs only an active controller. A controller fault can raise `RuntimeError`. |
| `status() -> list[tuple[float, int, float]]` | Six rows in motor order, each `(filtered_force_kgf, step_count, step_rate)`. Step rate is signed and in steps/s. |
| `pid_status() -> list[list[float]]` | Six rows in motor order, each `[filtered_force_kgf, step_rate, P, I, D, feedforward, bounded_rate, filtered_rate]`. Except for force, values are rates or rate contributions in steps/s. |
| `tightening_steps(motor: int) -> int` | Cumulative tightening pulses for motor index 0–5 in this session. |
| `stop() -> None` | Stop the workers and release resources. Open a new controller for another session. |

Invalid arguments raise `ValueError`. Controller faults, expired commands,
and unavailable feedback can raise `RuntimeError`. Use a `finally` block
to stop the controller even if a command fails.

### Typical force-control loop

This live example commands motor 0 to hold 0.1 kgf for one second. Run from
the checkout root on the Pi with the streamer running and the rig prepared
for motion. Stop any other controller before opening this one.

```python
from time import monotonic, sleep

from control_core import open_controller

controller = open_controller(motor=0)
try:
    startup_deadline = monotonic() + 5.0
    while not controller.ready():
        if monotonic() >= startup_deadline:
            raise TimeoutError("No fresh HX711 reading for motor 0")
        sleep(0.02)

    targets = [0.1, None, None, None, None, None]
    end = monotonic() + 1.0
    while monotonic() < end:
        controller.command(targets, command_timeout_s=0.2)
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

The controller smooths the validated force from the
[streamer](../stream-gpio/README.md#hx711-spike-validation). Install both
v2 socket endpoints together. A validated load at or above the configured
limit stops the session immediately.

When the streamer holds a first excursion and its raw load reaches the
limit, all enabled motors inhibit tightening. Loosening remains available.
The next fresh conversion on that tendon must be below the limit within
250 ms. A repeated overload, invalid reading or verification timeout ends
the session, even when missing sensors are otherwise allowed. Duplicate
timestamps cannot clear the inhibit. A real one-conversion overload can
therefore inhibit tightening without latching a fault.

Set per-motor `pid.kp`, `pid.ki`, `pid.kd`, and optional `pid.kff` in
`pins.json`. Shared settings include the force deadband in grams
(`pid_deadband_g`, overridden for one trial by `tuning_deadband_g`), force smoothing (`pid_filter_alpha`), output filter
time constant in milliseconds (`pid_output_filter_ms`), and maximum
step-rate acceleration in steps/s² (`pid_max_acceleration_steps_s2`).
Set the output filter or acceleration limit to zero to disable it.
Feedforward defaults to zero unless gain and target slope are supplied.

Run the simulated GPIO checks after installation:

```sh
python -m unittest discover -s control_core/tests
```

## Live webcam

With FFmpeg installed and the Pi account in the video group, run these commands
on the Pi from the checkout root to install the [user service](../systemd/spirob-webcam.service).

```sh
systemctl --user enable --now "$PWD/systemd/spirob-webcam.service"
```

On the viewing computer, keep this SSH tunnel open while monitoring.

```sh
ssh -N -L 127.0.0.1:8766:127.0.0.1:8766 spirob
```

Open [Spirob camera](http://127.0.0.1:8766/) and choose **Start camera**.
One viewer at a time can use /dev/video0. Stop the feed before recording with
another tool. The viewer requests 720p MJPEG at 15 fps and saves nothing.
The service runs with the Pi user session and listens only on loopback.

### Calibrate the C920 on a Mac

Use the following setup **instead of** the direct forward above. Close the
old forward on port 8766 first. From the repository root, prepare OpenCV once.

```sh
uv venv --python 3.11 .venv-webcam
uv pip install --python .venv-webcam/bin/python 'opencv-python-headless>=4.10,<5'
```

Forward the Pi viewer to port 8768 and run the local viewer on port 8766.

```sh
ssh -fN -o ExitOnForwardFailure=yes -L 127.0.0.1:8768:127.0.0.1:8766 spirob
.venv-webcam/bin/python control_core/webcam_local.py
```

In [Spirob camera](http://127.0.0.1:8766/), choose the 25 mm layout.
6 × 9 inner corners means 7 × 10 squares. A board with 6 × 9 squares
has 5 × 8 inner corners. Click **Start calibration** and pause at 15–25
different positions, including the edges. Tilt the flat board about both
axes and keep it in focus. Click **Stop & calibrate**. Disconnecting or
reaching 180 seconds also ends capture. Leave the Mac viewer running until
analysis finishes. Close the stream to release the camera.

The Mac writes original MJPEG frames directly to a new ignored
`data/archives/c920-calibration-*/video.mjpg` alongside capture metadata
and rejection counts. A successful fit adds `calibration.json` with
zero-based selected frame indices, camera matrix, OpenCV distortion
coefficients and pixel reprojection errors. Use it on native 1280 × 720
frames before rotating for display, with the same focus and zoom.
The viewer does not apply the correction automatically.

Run the synthetic checks with
`.venv-webcam/bin/python control_core/tests/test_lens_calibration.py`.
