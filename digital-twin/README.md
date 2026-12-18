# SpiRob digital twin

The twin connects [numeric-rigidlink](../numeric-rigidlink/README.md) arm
models to the [experiment runner](../experiment-runner/README.md) HTTP
interface and the [debug board](../debug-board/README.md). Completed recordings
can be opened in [motion board](../motion-board/README.md). The controller uses
the existing [control_core](../control_core/README.md) PID implementation and
rig settings from [pins.json](../pins.json).

The model, motor response and synthetic measurements are a working simulation.
The included motor scales, marker locations, noise and delays are initial
estimates. They need calibration against recordings before the twin can be
expected to match the physical arm. A simulation cannot produce the same
individual noisy measurements as an independent physical trial.

## Start

Install and start Docker with Compose v2, then run from the repository root.

```sh
make create-digital-twin
```

- [3D viewer](http://127.0.0.1:8080/) shows the arm, measured marker
  locations, tendon forces, motor steps and sensor readings.
- [Debug board](http://127.0.0.1:8010/) supports PID Multi and Continuous
  interaction. The other physical debug tools are unavailable in the twin.
- [Monitor](http://127.0.0.1:8020/) shows the live sensor, motor and pose
  values. `GET /api/status` returns JSON and `GET /api/stream` streams the
  same state as server-sent events every 100 ms.
- The experiment server listens at `http://127.0.0.1:8000`.

The ports bind to local loopback. On a workstation, forward them through SSH
to use the viewer from another computer. To stop the container, run
`make stop-digital-twin`. Inspect messages with
`docker compose -f digital-twin/compose.yaml logs -f`.

## Run an experiment

Use the same force table and HTTP request as the Pi, changing the host.

```sh
curl --fail-with-body --data-binary @spirob_force_actuation.csv \
  'http://127.0.0.1:8000/run?unit=N&all-points-clouds=1' -o result.csv
```

The runner's existing `/status`, `/observation` and `/run` handlers,
CSV validation, tendon-to-motor mapping, result export and recording code are
shared with the Pi. As on the Pi, this HTTP interface treats each input
value as kgf even when the query says `unit=N`. Blank tendon values release
that motor's controller. The twin rejects targets over the selected numeric
model's 50 N force limit or the configured rig limit.

Each run is kept under [data/digital-twin/runs](../data/digital-twin/runs/),
which is Git-ignored. The folder contains the usual actuation, controls,
poses, run metadata, diagnostics and result files. `twin.json` records the
resolved model, twin settings, rig settings, device and repository revision.
The twin keeps all its runs. To review them, start motion board with its
`--output-dir` pointing to this directory.

Debug-board sessions, viewer control and experiments share one motor lock.
The existing viewer sliders and CSV player use model units, which are N for
force models and mm for routed models. With six tendons, the PID controls
share the simulated motor and sensor response with the experiment server.
Models with another tendon count can be viewed but cannot use the six-motor
experiment and debug-board interfaces.

## Choose a model or configure the virtual rig

Select a configuration maintained in numeric-rigidlink. After changing a model
or settings file, rerun the command to restart the service.

```sh
make create-digital-twin TWIN_CONFIG=configs/maxwell.json
make create-digital-twin TWIN_CONFIG=configs/digital-twin-routed.json
# NVIDIA workstation with Docker GPU support and Compose 2.30 or newer
make create-digital-twin TWIN_DEVICE=cuda:0
```

The default is [digital-twin.json](../numeric-rigidlink/configs/digital-twin.json),
a four-substep force model chosen for CPU responsiveness. The routed example
also uses four substeps. These configurations change numerical
accuracy and have not been validated against higher-substep models or
measurements. Other model configurations may run slower than real time.
The monitor reports simulation speed relative to wall time. If it is below
1×, a wall-clock experiment advances the arm by less simulated time than
the experiment duration. Use a faster host or choose a suitable model
configuration before relying on timing.

Add simulation models and their parameters in numeric-rigidlink. The twin
constructs the selected model through its existing configuration loader and
simulation builder. The force and routed actuator interfaces are supported.

Configure the virtual device behavior in [settings.json](settings.json).
To keep an experiment-specific profile separate, copy that file within
`digital-twin/` and pass its container path, for example
`make create-digital-twin TWIN_SETTINGS=/repo/digital-twin/my-settings.json`.
Changes require restarting the service.

The profile specifies a random seed, motor response delay, steps per mm,
force per step for the force model and optional backlash. It also configures
load sampling, latency, bias and noise, plus mocap sampling, latency, jitter,
position and orientation noise, dropout, frame transform and marker link
indices. These are simulation parameters, not additional PID defaults.
Calibrate them against measured step, load and mocap recordings.

The force model approximates tendon tension from motor position using a
linear force-per-step scale. Routed models derive tension from the numeric
cable model and motor pull. Existing routed settings can limit the tension
that can be reached. In particular, the supplied routed configuration's
10 N/m cable stiffness reaches only about 0.06 kgf at its 60 mm pull limit,
before any effect of arm motion. Select or fit an appropriate numeric model
when a trial requires higher forces. If a solver produces a non-finite state,
the twin stops control, reports the fault and allows a reset in the viewer.
The default mocap cloud contains one synthetic point
per visible rigid body, so it does not reproduce a physical marker layout.
