# Whole-body kinematics

Work in progress. Collect free-space trajectories for short-horizon prediction.
[Grab-cylinder](../grab-cylinder/README.md) shares its Newton rollout workers,
[physical player](../grab-cylinder/RIG.md) and [workstation UI](../../experiment/frontend/).
The [digital twin](../../digital-twin/README.md) supplies the VFP fit and virtual motors.
[Rigid-link SpiRob](../../numeric-rigidlink/README.md) supplies the dynamics.
[Stream MoCAP](../../stream-mocap/README.md) and the [Pi controller](../../control_core/README.md)
provide measurements. Collection does not train a model.

## Start on the workstation

Use the repository Python environment with the numerical dependencies and
`data/digital-twin/models/vfp.bin`. Build once from the repository root.

```sh
npm --prefix research/whole-body-kinematic/frontend ci
npm --prefix research/whole-body-kinematic/frontend run build
.venv/bin/python research/whole-body-kinematic/server.py
```

Open [Whole-body kinematics](http://127.0.0.1:17683/). The default server
cannot deploy. Local previews need no Pi, mocap, camera or SSH connection.
Select **Kole**, **Gulam** or **Kole + Gulam** to use the same persistent SSH
workers as grab-cylinder. This sends simulator sources, available calibration
files, the fitted initial bends and motor tables to the selected machines.
Each needs a running twin container. Deployed VFP, Transmission and L2 profile
appear when their private fit files are installed. The worker checks the fits
against the same file hashes used by grab-cylinder.

### Choose a motion

**Presets** replaces the selected row and starts a preview. The other rows
stay intact. **Deploy** remains a separate action. The recording stores
the original preset options in `profile.preset` and the actual edited
knots in `profile.ticks` and `profile.values`.

**Figure 2** contains 26 characterization runs on M1 and M3 (89 min 20 s).
Each direction has four triangle rates, a slow onset probe, three long
creep tests, nested loops, matched target holds, two cycling programs and
a loading-order comparison with M4. **Canonical** adds 56 runs (87 min
10 s) covering all motors, antagonist pairs and rotating commands.
Rotation follows the configured guide order or its reverse.

Under **Batch run**, select either group or both and clear unwanted or
already recorded cases. Fixed batches use the original presets, independent
of edits in the preview and the shuffle limit. Times exclude setup and
archiving. Each job records its case name in `profile.preset.case`.

The six [calibration programs](../../experiment/calibration.py) follow the
manuscript's passive loading schedule. Probe (86 s), stepped loading (284 s),
creep and recovery (524 s), reversals (320 s), paired loading (200 s) and
validation (260 s) each include 12 s before and 20 s after at preload.
The manuscript's zero-based M1, M0, M2, M3, M5, M4 correspond to M2, M1,
M3, M4, M6, M5 here. Reversals and validation reverse this order. Reserve
validation for held-out evaluation.

Individual pulls use one motor or an optional partner.

* **Ramp, hold and recover** uses 2 s at preload, equal rise and fall
  times, a 5 s hold and 30 s recovery. The proposed factorial sweep calls
  for ten repeats at 0.5–3.5 kgf in 0.5 kgf steps and ramps of 0.5, 1, 2,
  5 or 10 s. The draft leaves the nine pairs unspecified. Select each
  combination manually. The app enforces its slope and pair limits, records
  the full recovery and does not wait for the tip to straighten.
* **Staircase** reproduces the [Exp 1 and 2](../../experiment/README.md)
  levels. A partner loads after the first motor and unloads last. Active
  motors cycle from zero and return to preload after the last dwell.
* **Long creep** (Exp 3) uses 30 s at preload, 25 midpoint levels over
  each 10 s leg, a 180 s peak hold and 300 s recovery on one motor.

The former staircase and creep scripts jumped between setpoints. These
presets ramp within each dwell at the fastest allowed whole-tick rate.
The fixed profiles use the same recording and controller path as Shuffle.

**Max tendon** caps each motor's target in the next **Shuffle 8** batch.
Choose 0.5–3.5 kgf in 0.5 kgf steps (default 3.5). Existing rows, presets
and manual edits keep the full range. The profile stores the original
shuffle cap in `shuffle_max_kgf`.

**Shuffle 8** draws 128 candidates. Each pull activates a rotating group of
guides with occasional reversals and simultaneous opposing loads. Ranking uses
the targets actually issued in this workspace, including partial runs. Every
100 ms it bins the six tensions in 0.5 kgf increments. Each recording counts
once per visited bin. The score averages inverse visit counts, weighted 45%
for six-motor combinations, 30% for opposing pairs and 25% for individual
loads with rising or falling ramps. The shortlist also rewards diversity
within the eight choices. Poses and camera data have no effect on selection.

The twin runs at 240 Hz with contact disabled. It replays the same 60 Hz
motor-order targets that go to the Pi, with the twin's motor delay and
interpolation. The four paths trace simulated link endpoints in the base
frame. Select a row to play it. Scrub, orbit or change view to inspect a bend.

Select a motor to drag its points or edit a target numerically. The first
and last points stay at preload. **Duration** rescales all times. **Lengthen
fast ramps** repairs just the segments above the rate limit. **Simulate**
updates an edited preview. **Recordings → Use profile** puts the saved
targets into the selected row for another preview or run.

| Quantity | Constraint |
| --- | --- |
| Per-motor target | 0–3.50 kgf, start and finish at 0.10 kgf |
| Opposing totals | M1 + M6, M3 + M5, M4 + M2 each at most 4 kgf, including preload |
| Maximum ramp | 1.60 kgf/s, covering edited R20 recordings. Most generated ramps use 0.72–1.00 kgf/s |
| Table | Up to 600 s and 256 points, aligned to 60 Hz |

## Record free motion

Update the Pi checkout on `main` first. Start the workstation in live mode.

```sh
.venv/bin/python research/whole-body-kinematic/server.py --live
```

**Deploy & record on spirob starts physical motion with one click.** Remove
the cylinder and clear the full reach of the arm. Keep the local stop
available. The simulator does not test clearance or self-contact. Keep the
page open. **Release to preload** ramps down. **Stop** ends command renewal.
Verify the final loads and controller state before handling the arm.

### Batch runs

**Batch run…** opens an editable schedule. It starts with 20 motions at
0.5 kgf and 50 each at 1.0, 1.5 and 2.0 kgf. Set a count to zero to skip
that limit. Review the folder, camera selection and counts. **Start** begins
physical motion. Keep the browser tab active, supervise the workspace and
keep the local stop available for the entire batch.

For **Coverage-guided shuffle**, the server generates fresh motions in ascending order of per-tendon cap.
It selects the top coverage-ranked shuffle candidate each time, without
playing the eight previews or using the selected manual sequence. Each
recording gets its own controller preflight, camera take when enabled,
verified archive, tracking report and log entry. The next choice uses the
actual recorded targets. Progress shows the completed count, cumulative
profile time and missing aligned poses from the last recording.

**Stop** and **Release to preload** both cancel all remaining trials.
An expired operator heartbeat, controller stop, camera failure, recording
error or archive failure also ends the batch. There are no automatic retries.
Inspect the last session before starting another batch with the remaining
counts. Missing mocap poses alone do not stop the batch.

### Experiment log

Each new recording attempt appends one row when it ends to
`experiment_log.jsonl` and `experiment_log.csv` in the selected workspace.
The JSONL file is authoritative. The CSV is a spreadsheet-friendly copy.
The session ID links both to the recording folder. Each row includes the
outcome, batch and trial identifiers when applicable, optional notes,
shuffle or preset settings, planned target peaks, recorded duration,
controller configuration, workstation commit, model, camera takes and
tracking summary. Per-body gap counts refer to aligned intervals. See
`session.json` for the interval timestamps and `job.json` for the commands.

Manual, batch and agent-operated trials use the same workstation recorder.
Automation must use the studio's `/deploy` or `/batch` operation with the
normal operator heartbeat, or the workstation `recordings.collect` function.
Running the Pi endpoint alone bypasses workstation archiving and logging.
Existing recordings are unchanged. If the workstation or drive fails
before a row can be written, check the session folder and Pi staging area.

In live mode a shuffle or **Refresh mocap** reads the current start. The fit
uses updating `arm_base` and any available `arm_L1`, `arm_L2`, `arm_L3`,
`arm_tip` positions at links 3, 7, 11 and 19. By default the tracked pivots
are link endpoints and the model uses grab-cylinder's base yaw. For other
pivots pass `--registration FILE.json` with `marker_offsets_mm` in each
body frame, `model_origin_in_base_mm` and `model_to_base_yaw_deg` as needed.
With only centered balls, a single point within 17 mm of a nominal station
radius below the base can seed that station at rest. Ambiguous stations
are skipped. A failed reading falls back to nominal rest. The estimate uses
smooth local bends and a preload simulation. It cannot recover hidden
material history or infer orientation from a single point.

The Pi independently rebuilds the table before opening the controller.
The fixed profile uses the existing preload procedure, controller watchdog,
fresh load readings, native force and travel limits from [pins.json](../../pins.json)
and operator heartbeat. Mocap is observation-only. Missing or frozen rigid
bodies, skipped frames, a disconnected mocap stream or a failed preview
do not pause or stop playback. The Pi keeps issuing and logging commands
on schedule. Loss of the operator heartbeat still stops motion.

XRKineScope is on by default and must confirm recording before motion
when selected. The laptop
requests all connected cameras on loopback port 8731 (`XRK_PORT`) and
stores all takes together under the recording's `video/` directory.
Install FFmpeg with H.264 VideoToolbox support and ffprobe on the Mac.
The next trial waits for camera writers to close and files to be archived.
Compression runs independently in one background worker at reduced priority,
one clip at a time, targeting 8 Mbps per camera. The worker only accesses
closed files. It verifies frame timestamps, dimensions, rotation and color
settings before atomically replacing the original. An encoding failure
keeps the affected source and allows collection to continue.

Keep the workstation server running and storage connected until the video
queue shows zero pending. Counts cover sessions since server startup, including
the active encode. An abrupt shutdown can leave pending sessions uncompressed.
The append-only experiment log records the pending handoff. Each final
outcome is appended to `video_encoding.jsonl` with the same session ID and
saved in `session.json`. Each saved MP4 and its JSON metadata
share a camera-prefixed stem such as `arm_cam1_clip-1798601843153`.
The numeric suffix comes from the camera recorder. The JSON `file`
field is relative to `video/`. The session and experiment log list both
paths relative to the recording folder in `takes`. The final encoding
record includes target and measured average video bitrates in bits per second.
Frame timestamps, camera calibration and scene metadata remain available
for future vision studies. Earlier sessions retain their per-camera folders.

## Files and timing

The default workspace is `data/whole-body-kinematic`. **Recordings → Choose
folder** opens the macOS picker. Choose an existing writable folder on
the Mac or an external drive. Alternatively pass `--workspace PATH` when
starting the server. The selection lasts until the server restarts or
you choose **Use default**. Reconnect a disconnected drive before deploying.
The verified Pi archive remains under `data/archives/`, separate from the
chosen folder, which holds the working copy and camera recordings.
Each session gets its own `recordings/<UTC>_<UUID>/` folder. Simulated motion
is shown in the preview only.

| File | Contents |
| --- | --- |
| `job.json`, `pins.json` | Profile, exact table, motor mapping, model, initial observations, camera requests and rig settings |
| `controls.jsonl` | Pi monotonic time in ns, phase, fractional table sample, targets, rates, measured kgf and motor steps |
| `mocap.jsonl`, `markers.jsonl` | Original pose frames and independent XYZ clouds in metres with matching wall stamps. Rigid quaternions use XYZW |
| `samples.npz` | One row per issued command with `monotonic_ns`, `sample`, `target_kgf`, `measured_kgf`, `motor_steps`, `body_names`, `world_m_xyzw` and signed `pose_minus_command_ms` |
| `summary.json`, `session.json` | Completion or stop status, stream issues, matched pose counts, camera take IDs and archive location |

### Tracking quality

The recording result and **Recordings → Tracking quality** show the missing
percentage for each rigid body during the issued profile, including partial
runs. Expand a body for the affected times. **Aligned** counts motor commands
with no usable pose in the nearest frame within 25 ms. **Motive** counts
missing poses among frames actually received between the first and last
profile commands. A stream outage can therefore leave gaps in Aligned even
if every received frame was complete. A dash means no frames were received.
Preload adjustment, manual release and settling are excluded.

The report treats absent or nonfinite poses and quaternions whose norm
differs from one by more than 0.02 as missing. It does not detect frozen
or mislabeled poses. Each gap gets a conservative interpolation estimate
based on the two surrounding observations.

| Label | Rule |
| --- | --- |
| Fixable | Observations at most 100 ms apart, within 6 mm and 15° of each other |
| Uncertain | Other bounded gaps with observations at most 300 ms apart |
| Lost | Longer gaps or no observation on either side of the gap |

These are screening heuristics. No poses are filled. Missing bodies and
unmatched commands retain NaNs in the aligned array. Inspect the raw frames
for frozen bodies before training. Loose balls have no measured quaternion.

`session.json` stores `poseQuality.rules` and both reports under
`poseQuality.aligned` and `poseQuality.mocap`. Each contains a frame count
and `bodies` keyed by Motive label, with missing count, percent and intervals.
Each interval's `first` and `last` are inclusive zero-based indices within
that stream's active rows. `start_s` and `last_s` are the first and last
missing timestamps in seconds relative to `origin_monotonic_ns`, the first
profile command. Use the recorded monotonic timestamps for forecast windows.
A NaN table sample denotes preload adjustment, recovery or settling.

The Pi stages files in `data/staging/whole-<UUID>/`. The workstation calls
[archive_staging.py](../../scripts/archive_staging.py) to verify SHA-256
checksums and prune closed, unchanged files. It keeps the original archive
in `data/archives/` and builds the working copy separately. If transfer fails,
check the controller and that all writers have closed before recovering with
`python3 scripts/archive_staging.py whole-<UUID>`. Keep all recordings out of Git.

Run the offline suite with
`.venv/bin/python -m unittest discover -s research/whole-body-kinematic`.
