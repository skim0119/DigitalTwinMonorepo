# SpiRob digital twin

Work in progress · independent Docker entry point in the monorepo

The goal is to run an existing experiment by changing only the Pi hostname.
The client should receive the same HTTP behavior, recording layout, units,
and timing conventions. Physical measurements vary between real trials.
We will measure prediction error against repeated trials and reserve exact
value comparisons for replay of recorded samples and deterministic fixtures.

## Available now

With Docker and Compose v2 running, use the repository root.

```sh
make create-digital-twin
# Switch models by recreating the service
make create-digital-twin TWIN_CONFIG=configs/maxwell.json
# NVIDIA host with Docker GPU support and Compose 2.30+
make create-digital-twin TWIN_DEVICE=cuda:0
make stop-digital-twin
```

Open [Viser](http://127.0.0.1:8080/) and the
[debug panel](http://127.0.0.1:8010/). For a remote workstation forward
both ports with SSH. First launch compiles Warp kernels. Inspect startup
with `docker compose -f digital-twin/compose.yaml logs -f`.
The health check tests viewer HTTP availability only.

The Python 3.11 container runs [run.py](../numeric-rigidlink/run.py)
in interactive mode. The [viewer](viewer/interactive.py) supports 3D
motion, CSV playback and export. The panel reuses [debug-board](../debug-board/README.md)
for continuous control on six-force models. Routed displacement controls
and CSV playback do not accept simultaneous panel commands. No Pi devices,
experiment server or synthetic sensor streams are connected yet.

## Ownership and runtime

- [numeric-rigidlink](../numeric-rigidlink/README.md) owns JSON loading,
  validation, geometry, solvers, material history, actuation and model
  construction. Add a model or parameter there and select its config path
  relative to that directory. Keep the config opaque to Compose. Restart
  after changing mounted code or JSON. Rebuild for dependency changes.
  Extend the simulator's common state and actuation interface there when
  a new model needs new capabilities. Avoid model-name branches in the twin.
- [pins.json](../pins.json) owns shared rig and PID defaults. The twin owns
  virtual device timing, calibration residuals and seeded fault scenarios.
  Save the resolved config, seed, device, code revision and clock mode in
  a separate metadata file so the runner's artifacts stay compatible.
- Start with one CPU simulation owner per rig. Move stepping out of the
  viewer loop. Queue timestamped commands, advance fixed physics ticks,
  and publish immutable samples to the recorder and a latest-frame buffer
  for Viser. Closing or slowing the browser must never stall recording.
  Keep the [MPC API](../numeric-rigidlink/api/README.md) separate because
  its step endpoint advances time and its default port overlaps the runner.

## Implementation sequence and exit tests

1. **Submit the same CSV.** Reuse [experiment-runner](../experiment-runner/README.md)
   server, table parser, Experiments, diagnostics and writers. Inject a
   hardware implementation through the existing constructor and make
   receive_poses and the clock injectable with Pi defaults. Start with
   ideal force tracking. Expose loopback port 8000 for /status,
   /observation and POST /run. Exercise the documented curl commands with
   only the host changed. Preserve blank, omitted and zero targets, limits,
   invalid input responses, pause, stop, failures and retention. The HTTP
   service interprets even unit=N as kgf. Convert once at the force boundary
   using spirob.data.NEWTONS_PER_KGF. Viewer force CSVs already use N.

2. **Close the motor loop.** Reuse [control_core](../control_core/README.md)
   control logic with virtual step/direction outputs and HX711 samples.
   Integrate signed pulses into spool travel, then use numeric-rigidlink
   cable mechanics to compute tension and advance the arm. Require a
   compatible displacement model for this mode. Model slack, saturation,
   quantization, tare, delay, noise and stale samples. Compare step counts,
   loads, PID response and fault stops to recorded traces. Keep hardware
   access disabled and fail startup on a missing virtual backend.
   Share the runner's ownership lock with debug-board and test HTTP 409
   in both directions. Port debug tools individually behind the same I/O
   interface. Add [stream-gpio](../stream-gpio/README.md) protocol replay
   for low-level clients only when needed.

3. **Generate mocap.** Transform link and marker poses into the calibrated
   capture frame. Sample independently of control with configurable latency,
   occlusion, jitter and dropout. Feed runner pose and cloud callbacks
   in meters and XYZW order with separate receive and source timestamps.
   Test the runner's 25 ms cloud pairing, missing fields and latest preceding
   control sample. Add an optional ROS 2 publisher container for clients
   requiring actual topics. Compare its output to the in-process path.

4. **Inspect and replay.** Overlay measured markers and frames on simulated
   geometry. Show target and measured tensions, motor steps, sensor age,
   visibility and faults on one timeline. Mount a Git-ignored directory
   under data/ for actuation.csv, controls.csv, poses.csv, run.json, raw
   streams and HTTP results. Open completed bundles in
   [motion-board](../motion-board/README.md) with its --output-dir option.
   Verify overlays, gap review and export with no twin-specific importer.

5. **Qualify parity and cost.** Run shared contract tests against captured
   Pi fixtures and the twin. Compare headers, row ordering, nulls, units,
   errors and replay values exactly. For held-out trials report pose and
   orientation error, force RMSE, step drift, lag and dropout rates against
   repeat-to-repeat variation. Set acceptance bounds from that variation
   before fitting. Benchmark real-time factor, missed deadlines, memory
   and CPU/GPU use headless and with the viewer. Use wall-clock pacing for
   live clients and seeded virtual time for offline tests. Report overruns
   explicitly and reduce render frequency before changing physics fidelity.
