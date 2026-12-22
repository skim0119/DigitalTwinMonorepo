# SpiRob experiment runner

![Library](https://img.shields.io/badge/Library-0F766E?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![HTTP API](https://img.shields.io/badge/HTTP_API-475569?style=flat-square) ![systemd](https://img.shields.io/badge/systemd-475569?style=flat-square)

**Uses on the Pi** [stream-mocap](../stream-mocap/README.md) · [`control_core`](../control_core/README.md) · [`stream-gpio`](../stream-gpio/README.md)<br>
**Used by** [`experiment`](../experiment/README.md) · [`debug`](../debug/README.md) · [`control board`](../debug-board/README.md) · [`digital twin`](../digital-twin/README.md)

The direct experiment scripts use this Python library to play actuation
tables, record load-cell and NatNet pose data, and generate diagnostics after
motion stops. Run the collectors from the Pi checkout or through an SSH shell.
See [Pi services](../systemd/README.md) for setup and
[the experiment commands](../experiment/README.md) for trial parameters.

Start the runner from the repository root so it reads the rig's
[`pins.json`](../pins.json). The systemd unit uses this working directory.

Run `make install` from the repository root to install the runner in editable
mode alongside `control_core`, the experiment package, and the debug
dependencies. The Pi needs the stream-mocap service for physical collection.

Each run stores `actuation.csv`, `run.json`, `poses.csv`, and `controls.csv`.
The runner buffers samples during motion and saves them after the controller
stops, including on handled faults. A process crash or power loss can lose
buffered samples. The metadata records the outcome and any error. Pose
positions are in meters and rotations use XYZW quaternion order. Use
`elapsed_s` to align the independently sampled pose and control streams.

Physical trials include the latest auxiliary load-cell snapshot in each
control row and pose-aligned export. `aux_raw` is signed ADC counts and
`aux_kg` is the streamer's uncalibrated conversion. `aux_received_s` is
the snapshot receipt time relative to trial start, which can be negative
during startup. The same snapshot can appear on multiple rows. Fields stay
blank in simulation, for null readings or after 250 ms without a snapshot.

Run the library tests with:

```sh
.venv/bin/python -m unittest experiment_runner.test_experiment
```

On the Pi, `make setup-pi` installs and starts `experiment-runner-server`.
The systemd service listens on TCP port 8000 and holds the hardware lock during each run. An overlapping experiment submission or a submission while a debug tool owns the motors receives HTTP 409; it is not queued. GET /status reports ready, running, or paused.
From a workstation on the lab LAN, replace `<pi-lan-ip>` with the Pi's LAN address.

For the browser workflow, open the [control board](../debug-board/README.md)
on port 8010 and choose **Experiments**. The board checks the uploaded CSV,
offers a marker-position toggle, and displays the latest ten runs with result
downloads. The API remains available separately for scripts:

- `POST /validate` checks a force table without starting the motors. Errors
  identify the first invalid row where applicable; send `Accept: application/json`
  to receive a JSON error.
- `GET /runs` lists up to ten recent HTTP runs, including failures and active
  runs. `GET /runs/<id>/result.csv` downloads a completed result when available.

`GET /observation` provides the latest base and tip pose, their Pi monotonic
receive times and Pi bridge timestamps, the current trial's latest controls, and the
zero-based upload-to-motor mapping. The control fields use motor order. The
`server_time_s` field uses the same Pi monotonic clock as the receive times,
so clients can compute sample age without synchronizing clocks. Controls are
null outside a trial. Check pose timestamps and ages before using an observation.

Upload a table and save its result with:

    curl --fail-with-body --data-binary @spirob_force_actuation.csv 'http://<pi-lan-ip>:8000/run?unit=N' -o result.csv

To show the input filename in the board's history for a `curl` upload, include
`-H 'X-Experiment-Filename: spirob_force_actuation.csv'`. Board uploads record
the selected filename automatically; older runs without one show their time.

To also record point clouds synchronized to the pose stream, add the
`all-points-clouds=1` query flag:

    curl --fail-with-body --data-binary @spirob_force_actuation.csv 'http://<pi-lan-ip>:8000/run?unit=N&all-points-clouds=1' -o result.csv

The flag requests NatNet through stream-mocap and waits for a nonempty
cloud before motion. The same NatNet frames supply rigid-body poses. Existing CSV fields
`ros_stamp_ns` and `cloud_ros_stamp_ns` retain their names for compatibility.
They contain Pi wall-clock timestamps after polling the corresponding receiver.
The first observation request after idle can return before new poses arrive.
Check `received_s` and poll again if necessary.

The downloaded `result.csv` has one row per recorded pose message. Each rigid
body has seven columns named for the body, such as `arm_tip_x_m` through
`arm_tip_qw`. Missing bodies leave their columns blank. Tendon columns use the
latest control samples at the pose receive time.

With cloud capture enabled, the row also contains the latest unused nonempty
cloud received within the preceding 25 ms. Marker coordinates occupy columns
such as `point_1_x_m`, in cloud order. Unmatched and unused marker fields are
blank. The cloud has its own `cloud_elapsed_s`, `cloud_ros_stamp_ns`, and
`cloud_frame`. `cloud_minus_pose_s` gives the receive-time offset. The Pi also
retains raw pose and cloud records.

For an entire run, omit a tendon column to leave its motor idle. Keep the remaining
columns in tendon order. An empty cell stops tension control for that tendon
until its next numeric entry. Zero commands zero tension. Load monitoring
continues and the result CSV leaves the inactive target blank.

For this service, one input unit commands one kgf, including when labeled N.
The normal controller tension limit applies. Each result row contains an arm
body pose and, for each tendon, the target, measured load, sample time, and
signed motor step count from the latest control sample at or before that pose.
The download appends `tendon_1_position_steps` through `tendon_6_position_steps`
in upload order. Counts track net step pulses since the server started.
Telemetry fields are blank before the first control sample.
On the Pi, raw HTTP trials under `server-runs` are preserved, including
failures and partial recordings. The list is limited to ten; storage is not
automatically pruned because physical recordings must first be copied to a
local archive and verified file by file. Remove only closed, unchanged files
after verification. `--keep-runs 0` is accepted for compatibility; positive
values are rejected to prevent unverified recordings from being deleted.

To change wiring, copy the packaged
experiment_runner/config.ini and pass its path with --config. The six motor
IDs correspond to tendon_1 through tendon_6 in upload order.
