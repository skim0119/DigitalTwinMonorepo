# SpiRob control board

![Dashboard](https://img.shields.io/badge/Dashboard-7C3AED?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Web UI](https://img.shields.io/badge/Web_UI-475569?style=flat-square) ![systemd](https://img.shields.io/badge/systemd-475569?style=flat-square)

**Uses on the Pi** [`control_core`](../control_core/README.md) · [`debug`](../debug/README.md) · [`experiment-runner`](../experiment-runner/README.md)<br>
**Simulation backend** [`digital-twin`](../digital-twin/README.md), which uses [`numeric-rigidlink`](../numeric-rigidlink/README.md)<br>
**Recording review** [`motion-board`](../motion-board/README.md) provides a separate 3D viewer and editing tools.

The control board was previously called the debug board. Its directory and
service names remain `debug-board` and `spirob-debug-board`.

On an idle Pi, run `make setup-pi` from the repository root. Open
`http://<pi-lan-ip>:8010/` on a device on the trusted lab network.
Anyone with network access can start and stop tools. Keep the port private.

The board runs one child at a time. Stop sends Ctrl-C so the tool can release
the motors and finish writing its logs. Closing the browser leaves the tool
running. Reopen the board from any device to see its state or stop it.
PID Multi writes its usual files under `output/`. For device or
startup errors, run `journalctl -u "spirob-debug-board@$USER.service" -e`.

The web server uses Python's standard library and serves the board and its
experiment page.

The experiment runner indicator reads its status on localhost port 8000.
An active experiment blocks debug launches. While a board tool owns the motors,
experiment uploads return HTTP 409 and can be retried after the tool exits.
The Pi releases the shared lock automatically on tool exit, including crashes.

## Experiments

Choose **Experiments**, select a CSV, and review the first validation error or
the row count and duration. The checker uses the runner's actual CSV parser
and force limits; it does not move the arm. Select **Include mocap marker
positions** to add point-cloud positions to the result alongside the
rigid-body poses. Then select **Run experiment**. Only one control tool or
experiment can own the motors at a time.

To draw a test instead, choose **Design profile**, set its duration and plot
scale, then click a tendon graph to add points. Drag points and their square
Bézier handles, or edit their time and force below the graphs. Unchecked tendons
stay idle. Curves are sampled at most 0.1 seconds apart and held between
samples. The board converts the profile to a CSV and uses the same validation,
run, and download workflow.

The page lists the latest ten HTTP uploads, including runs started with
`curl`, their status, recording time, CSV size, and download and preview buttons
when the result is ready. The preview opens in a separate tab and plots body
positions, tendon force and motor steps from the result CSV; the full recording
is available to download.
Recording duration spans the first and last saved pose samples.
Older runs without recording metadata show submission time and planned duration.
The run continues if the page is closed; reopen it to download the result. Input forces
are in kgf. An omitted tendon column or an empty tendon cell leaves that
motor idle. See the [experiment runner](../experiment-runner/README.md) for
the CSV format, mocap setup, and command-line API.

The Pi preserves raw runs; the page shows only the latest ten. Remove older
physical recordings only after archiving and verifying them locally. New twin
uploads are retained for the latest ten runs; recordings made before this
retention policy are preserved.

## Motor controls

**Home arm** runs the calibrated homing routine once. “Arm homed” means the tip and all six loads passed the verification hold. Use **Stop tool** to interrupt it. Each run writes a CSV under `output/debug/`.

**PID Multi** starts at 0.1 kgf on all six channels. Use the sliders arranged in a ring to
set targets from 0 to 5 kgf in 0.05 kgf increments. Each slider shows the
target and the filtered load-cell reading. The board displays motors in
physical order: 0, 1, 4, 5, 3, 2. Targets persist until adjusted or the tool stops.

**Visual winding** uses the Xbox tool's manual mode and step rate. Tap for one
104-step jog, or hold to renew motion. Each renewal has a bounded step target,
so losing the browser connection cannot sustain winding. Counts are relative
to launch. As with the gamepad, manual mode does not monitor tendon force.

**Continuous interaction** starts all six PID targets at zero. Touch near a
motor spoke to set force from the center outward. Multiple fingers can set
different motors at once. Releasing a finger lets its target decay toward
zero on the Pi, even if the browser disconnects. Maximum defaults to 1.5 kgf
with a 1–3 kgf slider. Decay defaults to 0.10 kgf/s and is adjustable from
0.01 to 1.00 kgf/s. Green shows target force and blue shows measured force.
Readings beyond the chart maximum reach the outer ring.

**Watch posture** lists live `arm_*` body names from [stream-mocap](../stream-mocap/README.md) below
the tool buttons. The list refreshes at most once per second. Bodies disappear
after two seconds without an update.
