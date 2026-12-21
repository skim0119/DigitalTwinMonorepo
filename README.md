# Monorepo for Soft-Arm Digital-Twin Experiments

This monorepo was developed for soft-arm motion-capture experiments, mainly for monitoring and controlling tendon-driven or pneumatic soft actuators.
The tools cover Raspberry Pi setup, hardware debugging, and simulation. The physical SpiRob arm and its rigid-link twin share a browser panel for continuous tendon-force control.

While the tools and scripts are intended for general use, their style and arrangement are largely tailored to the latest experiments, which include [modular FREEs](https://advanced.onlinelibrary.wiley.com/doi/10.1002/aisy.70465) digital twin work and TPU-based 3D Spirob digital twin work.

I expect some of the tools and directions provided here can be reused in future research, especially with AI tools to make them easier to migrate and adopt.
In fact, the motivation for this set of tools is to centralize experimental protocols to assist AI, provide experimental APIs to hand over parts of experiments within safety limits, and set up a digital twin with the same API for more advanced operations.

## Where the tools run

![Local computer for submission and review, Pi for control, physical arm with OptiTrack, and workstation for simulation and fitting](docs/system-map/preview.png)

Open [the interactive system map](docs/system-map/index.html) in a browser
from your checkout. Select a station to find its tools, or trace commands,
load feedback, motion capture and recordings. The animation illustrates
signal direction and does not connect to the rig.

The [experiment runner](experiment-runner/README.md) and
[debug board](debug-board/README.md) run on the Pi or the
[digital twin host](digital-twin/README.md). The Pi drives the arm and
receives OptiTrack data. The twin generates its own sensor readings.
The [rigid-link fitter](numeric-rigidlink/README.md) can evaluate independent
simulation worlds in parallel.

## Run the digital twin locally

Have Docker running with Compose v2. From the repository root run
`make create-digital-twin`, then open the [3D viewer](http://127.0.0.1:8080/)
and [debug panel](http://127.0.0.1:8010/). Run the [GPIO monitor](stream-gpio-monitor/README.md)
separately and select **Local**, then **Connect**.
Stop with `make stop-digital-twin`.
The [digital twin](digital-twin/README.md) provides the 3D viewer, simulated
sensors, debug controls and the experiment upload interface. Its model,
ports and virtual sensor settings are in [settings.json](digital-twin/settings.json).

## Install on the Raspberry Pi

Start with Ubuntu 24.04 arm64 on a Raspberry Pi 4 and **ROS 2 Jazzy**
installed under `/opt/ros/jazzy`. Use the system Python that matches ROS
(3.12 on this image). Install the remaining build dependencies.

```sh
sudo apt update
sudo apt install build-essential cmake git libboost-system-dev libeigen3-dev device-tree-compiler python3-venv python3-colcon-common-extensions ros-jazzy-ros-base ros-jazzy-tf2-ros ros-jazzy-sensor-msgs ros-jazzy-rosidl-default-generators
cd ~/spirob_py_code
make setup-pi
```

Run setup while the rig is idle. It builds the [ROS 2 mocap overlay](ros2/README.md)
and restarts the [Pi services](systemd/README.md). The first build needs GitHub
access for libmotioncapture and VRPN. No separate ROS workspace is required.

## Brief description of available tools

This is a monorepo in which most subfolders are independent and may have their own installation or setup procedures.
There are a few exceptions. Simple standalone Python scripts are included in `debug/`, and the main installable control library is in `control_core/`.

The main repository contains shared configurations and support scripts that may be needed during initial setup. Installation instructions are in the tool READMEs.

| Tool | Tags | Purpose | Where it runs or is used | Status |
| --- | --- | --- | --- | --- |
| [`debug/`](debug/) | ![Utility](https://img.shields.io/badge/Utility-9A3412?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) | Standalone hardware debugging scripts. Lightweight dependencies in `requirements.txt` | Raspberry Pi for hardware checks | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`control_core/`](control_core/README.md) | ![Library](https://img.shields.io/badge/Library-0F766E?style=flat-square) ![C++](https://img.shields.io/badge/C%2B%2B-475569?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) | Installable motor control library. | | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`ros2/`](ros2/README.md) | ![Service](https://img.shields.io/badge/Service-1D4ED8?style=flat-square) ![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2_Jazzy-22314E?style=flat-square) ![C++](https://img.shields.io/badge/C%2B%2B-475569?style=flat-square) | Publishes OptiTrack rigid-body poses and TF transforms via VRPN. The experiment runner requests NatNet marker clouds on demand. | Raspberry Pi 4 | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`experiment-runner/`](experiment-runner/README.md) | ![Library](https://img.shields.io/badge/Library-0F766E?style=flat-square) ![HTTP server](https://img.shields.io/badge/HTTP_server-1D4ED8?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) | Python playback and recording library with an HTTP experiment server. | Raspberry Pi | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`motion-board/`](motion-board/README.md) | ![Dashboard](https://img.shields.io/badge/Dashboard-7C3AED?style=flat-square) ![TypeScript](https://img.shields.io/badge/TypeScript-475569?style=flat-square) ![JavaScript](https://img.shields.io/badge/JavaScript-475569?style=flat-square) | Local viewer for inspecting and cleaning saved experiment recordings. | Local computer (Node.js), used in a browser | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [XRKineScope](https://github.com/UIUC-Robotics/XRKineScope) | ![Viewer](https://img.shields.io/badge/Viewer-7C3AED?style=flat-square) | Overlays OptiTrack motion capture data on a live camera view. | Phone | ![Standalone](https://img.shields.io/badge/Standalone-0369A1?style=flat-square) |
| [`stream-gpio/`](stream-gpio/README.md) | ![Service](https://img.shields.io/badge/Service-1D4ED8?style=flat-square) ![C++](https://img.shields.io/badge/C%2B%2B-475569?style=flat-square) | C++ service on the Pi that streams GPIO levels and can read HX711 load cells for monitoring and force control. | Raspberry Pi | ![Stable](https://img.shields.io/badge/Stable-15803D?style=flat-square) |
| [`stream-gpio-monitor/`](stream-gpio-monitor/README.md) | ![Dashboard](https://img.shields.io/badge/Dashboard-7C3AED?style=flat-square) ![Rust](https://img.shields.io/badge/Rust-475569?style=flat-square) | Rust monitor that connects to the Pi over SSH and serves a browser dashboard. | Local computer (Rust), used in a browser | ![Stable](https://img.shields.io/badge/Stable-15803D?style=flat-square) |
| [`debug-board/`](debug-board/README.md) | ![Dashboard](https://img.shields.io/badge/Dashboard-7C3AED?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![JavaScript](https://img.shields.io/badge/JavaScript-475569?style=flat-square) | Control board for live tendon tools, experiments, and result downloads. | Raspberry Pi or rigid-link simulation host | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`experiment/`](experiment/README.md) | ![Utility](https://img.shields.io/badge/Utility-9A3412?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) | Scripts and protocols for collecting SpiRob measurements. | Raspberry Pi | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`digital-twin/`](digital-twin/README.md) | ![Simulation](https://img.shields.io/badge/Simulation-BE185D?style=flat-square) ![Docker](https://img.shields.io/badge/Docker-475569?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![Web UI](https://img.shields.io/badge/Web_UI-475569?style=flat-square) | Interactive simulated arm and debug panel | Local or GPU host | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`numeric-rigidlink/`](numeric-rigidlink/README.md) | ![Numerical](https://img.shields.io/badge/Numerical-BE185D?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) | Rigid-link SpiRob simulation with interactive control and experiment replay. | Simulation host | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`scam/`](scam/README.md) | ![Numerical](https://img.shields.io/badge/Numerical-BE185D?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) | ElasticaSCAM methods for detecting contact along a Cosserat rod. | Research workstation | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`deployment_loihi/`](deployment_loihi/README.md) | ![Numerical](https://img.shields.io/badge/Numerical-BE185D?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![C++](https://img.shields.io/badge/C%2B%2B-475569?style=flat-square) | Offline replay of the spiking tendon controller on an emulator or Loihi 1. | Emulator or Loihi 1 host | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |
| [`numeric-elastica/`](numeric-elastica/README.md) | ![Numerical](https://img.shields.io/badge/Numerical-BE185D?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) | Package scaffold for Elastica-based rod modeling. | Research workstation | ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) |

See the [debug tools README](debug/README.md) for Xbox jogging and PID tuning.

## Our Raspberry Pi setup

We developed and ran the Spirob experiments on a Raspberry Pi 4 Model B. The Pi controls six tendon motors through STEP/DIR drivers and reads tendon loads through HX711 modules. The mocap bridge supplies live poses over ROS 2.

![Spirob lab setup showing load-cell feedback, motor control, and ROS 2 motion capture](docs/pi-setup.svg)

The GPIO streamer reads the HX711s and publishes telemetry for the monitor over WebSocket. Live experiments use the native PID and motor workers in `control_core`.

### Default signal wiring

Each of the six channels uses the same signal layout.

```text
Raspberry Pi 4                          Motor driver
  STEP/PUL output --------------------> STEP/PUL input
  DIR output -------------------------> DIR input

Raspberry Pi 4                          HX711
  PD_SCK output ----------------------> PD_SCK input
  DOUT input <------------------------- DOUT output
```

The table lists the default **BCM GPIO numbers** for the signal lines. Use the
BCM numbers when looking up the corresponding pins on the Pi header.

| Motor | STEP/PUL | DIR | HX711 PD_SCK | HX711 DOUT |
| --- | --- | --- | --- | --- |
| 0 | 4 | 27 | 3 | 2 |
| 1 | 10 | 9 | 6 | 5 |
| 2 | 18 | 14 | 11 | 7 |
| 3 | 23 | 1 | 13 | 21 |
| 4 | 22 | 25 | 20 | 17 |
| 5 | 26 | 0 | 19 | 12 |

[`pins.json`](pins.json) is the master pin map. When a signal moves, update
the corresponding motor's `pul`, `dir`, `sck`, or `dout` entry.

Linux generates the HX711 clock pulses and reads DOUT through its HX711 driver.
For HX711 wiring changes, also update the matching `spirob-hx711-N` node in
[`stream-gpio/spirob-hx711.dts`](stream-gpio/spirob-hx711.dts). Its
`sck-gpios` and `dout-gpios` must match `pins.json`. The default overlay
disables SPI0 because motor 2's HX711 uses GPIO 11 and GPIO 7. Rebuild and
install the overlay on the Pi with `make setup-pi`, then reboot when the rig is
idle.

For tool-specific hardware details, see the [GPIO streamer](stream-gpio/README.md), [control library](control_core/README.md), and [experiment runner](experiment-runner/README.md) READMEs.

## Shared experiment and simulation data

The private [SpiRob dataset](https://huggingface.co/datasets/skim0119/tendon-driven-spirob-kinematic) mirrors the
Git-ignored root directory `data/`. Hardware recordings go in `experimental/<run-id>/`,
simulation trajectories in `numerical/<run-id>/`, and training inputs or analyses in
`derived/<dataset-id>/`. Each folder can contain multiple related files. Keep executable
scripts and reusable configuration in Git. Include units, frame conventions, completion
status, source run IDs, and the generating Git revision in the run manifest when known.

With the `hf` CLI installed, authenticate with `hf auth login` using an account with
access to the dataset. From the checkout root:

```sh
make sync-data
make sync-data RUN=experimental/pi-outline-20261206T070101Z
make sync-data REVISION='<dataset-commit>' DATA_DIR=/tmp/spirob-replay
```

`sync-data` downloads from the Hub. A pull can replace a local file at the same path,
so finish new work under a fresh run ID. Use a fresh `DATA_DIR` for an exact historical
snapshot because downloads preserve extra local files. Use the dataset commit in
training configurations to reproduce a specific version.

The motor-scale scripts take the data folder explicitly. `scripts/motor_scale/collect.py`
**actuates the physical rig** for missing blocks. `scripts/motor_scale/prepare.py` processes
existing results locally and accepts a second directory for derived files.
