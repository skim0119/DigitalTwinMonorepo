# Collect physical cylinder grasps

Work in progress. [Cylinder grasp](README.md) supplies the planner and independent
simulation demo. The [Pi controller](../../control_core/README.md) tracks force,
[stream-mocap](../../stream-mocap/README.md) supplies poses and
[Camera rig](../../camera-rig/README.md) records tracked USB cameras.
The [experiment runner](../../experiment-runner/README.md) supplies the motor
map, hardware lock convention and auxiliary recorder.

**Start on the workstation.** The Pi runs the timed commands and acquisition.
An unconfigured checkout cannot issue a grasp. The rehearsal's limits are
synthetic. Physical tracking, contact and camera timing require a connected check.

## Laptop USB cameras

Start the [terminal recorder](../../camera-rig/README.md#laptop-experiment-recorder)
on the laptop running this collector. Set `cameras` to `[]` in the Pi setup.
Add `--mac-cameras` to `--capture 10`, `--check` or `--live`. Each session
starts recording before Pi acquisition and closes after the Pi reports back.
The Pi checks tracked webcam bodies. The local session archive contains
`laptop-video.json` and a `laptop-video` link to the matching drive folder.
Keep the drive mounted. For estimated Pi monotonic time, add
`clock.pi_minus_mac_ns` to laptop frame arrival times and subtract each
profile's `arrival_lag_ms` converted to nanoseconds. Check timing with a
tracked motion before using the data for contact labels. The clock estimate
uses the shortest of ten round trips at startup and does not model drift.
The Pi camera and ROI instructions below apply only to Pi-connected devices.

## Bring up the rig

1. On the idle Pi, use the existing checkout on main.

   ~~~sh
   cd ~/spirob_py_code
   git branch --show-current
   git pull --ff-only origin main
   .venv/bin/python -c 'import numpy, websockets, control_core._native, stream_mocap'
   systemctl is-active "spirob-gpio@$USER" "spirob-mocap@$USER"
   command -v ffmpeg fuser
   ~~~

   See [Pi services](../../systemd/README.md) if the installation is missing.
   Use the same account for SSH and the two streamers. Check V4L2 permissions
   and close any other camera viewer or controller. Enable tracking in Motive.
   The rig needs a clear swept volume, a fixed cylinder and the usual local
   means to stop the drives. A remote stop depends on communication.

2. In the workstation checkout, use the [twin environment and fitted VFP
   model](../../digital-twin/README.md#switch-arm-models), NumPy, SciPy and a
   C++17 compiler. The Pi only receives the planned table and session metadata.
   The SSH alias `spirob` must support noninteractive ssh and scp.

   ~~~sh
   grab() { .venv/bin/python research/grab-cylinder/collect_rig.py "$@"; }
   grab --scan
   ~~~

   Scan reads the tracked bodies and lists Pi video devices. It opens no motor
   controller. The workstation setup lives at `data/grab-cylinder/setup.json`.
   Use `grab --init` only if the file does not exist. Use `--profile PATH` for
   another setup. You can run `grab --rehearse` entirely offline at any time.

3. Fill in the profile using the measured fixture and the working limits for
   this apparatus. Keep calibration and recordings under `data/`.

   | Field | Meaning |
   |---|---|
   | `cylinder`, `length_mm` | Exact tracked name such as `arm_cyl_30mm` and full usable cylinder length. The suffix gives the **radius** in mm. |
   | `center_in_body_mm`, `axis_in_body` | Offset from tracked origin to cylinder midpoint and a signed unit axis, both expressed in the tracked cylinder frame. Reversing the axis reverses winding and axial conventions. |
   | `model_to_base_yaw_deg`, `model_origin_in_base_mm` | Registration of the model in the base rigid body. Confirm the inherited yaw and origin against this mount. The base must have the calibrated vertical alignment. |
   | `marker_links`, `marker_offsets_mm` | Map body names to zero-based link ends. The previous mount used `arm_tip` at 18 and `arm_L2` at 6. Add L1 or L2 when available. Each offset points from marker origin to link end in that marker's frame. Omitted offsets mean zero. |
   | `target_limit_kgf`, `trip_kgf`, `slew_kgf_s` | Verified per-tendon target ceiling, measured force trip and maximum rate of change of the target. Require 0.1 < target < trip ≤ the native force ceiling. The global ceiling alone gives no operating range for a grasp. |
   | `cameras` | Use the [Pi calibration page](../../camera-rig/README.md) before recording. Enter only the name, device and fps for each webcam. The Pi stores the calibration and loads it at preflight. Stop the calibration server before starting the collector. An empty list collects without video. |
   | `require_aux` | With true, require a fresh auxiliary reading before starting. The recorder writes the stream separately. It never enters the controller or determines grasp success. |
   | `goals`, `rounds`, `speed` | Each goal is [winding ±1, axial mm from center, angle to the cylinder axis in degrees]. 90° is perpendicular. Speed from above zero through 1 scales the ramps. The slew limit can slow them further. |

4. Start at the normal relaxed preload with all six channels near 0.1 kgf.
   There is no automatic homing or initial straightening. Use one check on
   the prepared rig. From the workstation run

   ~~~sh
   grab --live
   ~~~

   Optionally add `--video-dir /Volumes/DRIVE/FOLDER` for a second verified
   camera copy. The destination must already exist.

## Run one placement

- **r** reads one fresh snapshot and reloads the profile. **g**, **n** and
  **s** change goals, rounds and speed for the current placement. Any motion edit
  invalidates the earlier plan.
- **o** sets the [post-processing ROI](../../camera-rig/README.md#choose-a-region-for-post-processing)
  for each selected camera. Enter four space-separated pixels such as
  `160 90 960 540` for left, top, width and height. Enter `full` to keep
  the whole frame, `saved` to use the camera default or press Enter to
  keep the selection. ROI changes preserve the plan and the original video.
- **p** solves and saves all trials, including releases. Inspect predicted
  hold positions, angles, turns and the matrix of distances between final
  arm shapes. The planner keeps safe-to-simulate misses as attempts.
  An entry marked matched is only a prediction.
- **c** checks the cameras, auxiliary stream, mocap and controller at rest
  without commanding motion. The noninteractive equivalent, `grab --check`,
  also plans from a new snapshot. `grab --plan` stops after planning.
- Type **run** to start that batch. The Pi rechecks the actual start before
  the first command. Let the sequence finish automatically. The timing
  estimate excludes transfer and any extra settling. **release** then Enter
  requests a slew-limited return to preload while feedback remains valid.
  **Ctrl+C** requests a stop without further recovery motion. After a hard
  stop tension may remain. Check the final readings and the rig locally.
- After a completed batch and verified archive, reorient the cylinder, update
  the profile if needed, and press **r**. **q** quits the menu.

## What the planner and controller do

The workstation registers world poses in meters and XYZW quaternions against
the base, then fits smooth local bends to the observed link ends. The first
reference curvature is an estimate. The snapshot cannot identify plasticity
or the full tendon history. The planner carries hidden state continuously
through predicted releases and subsequent grasps. Each repetition targets the
same angle and location with a separate search. The bend seeds rotate with
cylinder azimuth. For each candidate the planner scales the guide pulls into
the working envelope and stretches ramps **before** running the fitted twin.
Long ramps use a smaller candidate population. The model checks separation
and return to preload under three friction settings. Success is uncertain,
especially far from the demonstration placement.

A single selected force table runs locally on the Pi. The table holds **kgf
in motor order**. Virtual motor positions stay in the solver. At about 60 Hz
the scheduler interpolates by elapsed monotonic time and feeds targets and
slopes to the native force PID. Shared settings come from root `pins.json`.
There is no learned policy, online replanning or image-based feedback.
The checked shape may differ in the physical experiment.

The controller requires fresh load readings, stable preload within 0.03 kgf,
a clear predicted return, and initial marker agreement within 6 mm. The
fixed cylinder must stay within 3 mm and 3° of the planned pose. At each
return, marker drift must be under 4 mm and loads back at preload for at
least 250 ms. A timeout, missing feedback, force or travel fault, overdue
command, or lost operator heartbeat stops the run. Native step bounds,
cumulative tightening limit, watchdog and overload protection remain active.
The cumulative cap applies across the entire batch. A stable marker reading
cannot prove that the physical cylinder has been released.

## Recordings and recovery

The Pi writes under `data/staging/grab-UUID/`. After closing the streams,
the workstation uses [archive_staging.py](../../scripts/archive_staging.py)
to copy to a unique `data/archives/` folder, verify SHA-256 and remove only
unchanged closed files. Keep that archive intact. If the link fails, verify
controller status, residual loads and that all writers have closed. Use the
session key printed at launch, including its `grab-` prefix.

~~~sh
python3 scripts/archive_staging.py grab-UUID
.venv/bin/python research/grab-cylinder/index_session.py PATH_TO_ARCHIVED_GRAB_FOLDER
~~~

The archive includes the setup, 60 Hz target table, Pi settings, command
and measurement times, signed motor counts relative to session start, step
rates, mocap, auxiliary readings, optional camera streams, trial UUIDs, phase
boundaries, final readings and errors. `trials.jsonl` distinguishes completed,
partial and unstarted trials. A completed command sequence leaves the actual
grasp outcome unlabeled. Never treat tendon tension as measured contact force.

The workstation keeps predictions in `data/grab-cylinder/plans/` and derives
`trials.csv` and `alignment.csv` in `data/grab-cylinder/index/SESSION/`.
Alignment uses zero-based nearest rows and signed stream-minus-control time
differences in ms. Inspect large offsets and any missing readings before
labeling. Tension RMSE compares the sampled load at command issue to that
target and includes tracking delay. Offline test records stay under
`data/grab-cylinder/rehearsals/`.
