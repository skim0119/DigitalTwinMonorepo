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

## Live R20 trials in the browser

On the laptop, run
`.venv/bin/python research/grab-cylinder/collect_rig.py --live`
from the repo root. Open the [grasp planner](http://127.0.0.1:17682/).
In **Live rig**, **Auto** prefers the rigid body `arm_tip` when visible.
Otherwise it tracks a single centered ball. Align the rigid pivot with the
ball center. Use **Detect** after swapping mounts. Keep the R20 triangle
described [below](#register-arm_cyl_r20) and the auxiliary sensor connected.
This test profile assumes the ball center extends 11.8 mm along the final
link and the cylinder ball extends 8 mm beyond the tip face. It supersedes
the usual setup profile. Check the estimates against the mounted geometry.

**To run without a twin**, open **Live rig** (or **Experiment** on a narrow
screen). **New force profile** opens a 13 s table at preload. Edit the pulls
before starting. **Use profile** copies the exact targets from a recording
into a new trial for review. Both read a fresh measured setup and work when
the rest fit or simulation fails. Continue at step 5.

1. Leave **Offline** off and press **Refresh**. In **Adjust goal** set
   speed, position, angle
   and winding and press **Plan this goal**. Optimization runs during
   planning. Select a row in **Compare plans** and inspect the approach,
   hold and release. **Attempt** flags a missed criterion. A missed grasp
   can be recorded if the physical checks pass. Offline and 10% plans
   stay simulation only.
2. **Deploy** opens **Experiment** with the measured plan's saved targets
   and any available prediction. No new mocap reading, physics replay or motor command
   occurs here. For a manually selected point PID trial, predicted contact,
   overlap, self-contact and incomplete release are advisory. Inspect the
   trajectory and adjust the forces before confirming motion. An invalid
   command table or missing measured start still prevents execution.
   A placement change warns on screen. Deploy keeps the selected forces.
   Refresh and replan if you want a new motion for the new placement.
   The ball must be the
   unique free point between 90 and 290 mm from the base after excluding
   the R20 markers. One point leaves the rest shape and material history
   uncertain. Deploy uses the selected absolute guide tensions including
   the planned release. Change speed in Adjust goal and replan.
   Leaving Experiment disarms the prepared motion.
3. Leave **XRKineScope** off for mocap, motor steps, target and measured
   forces, and auxiliary labels only. Off makes no camera requests.
   On checks the laptop's XRScope recording API on loopback port 8731
   (override with `XRK_PORT`), uses all linked cameras, waits for recording
   confirmation, requests deferred baking and stops the takes after the Pi
   finishes. Check the camera names before starting. The job records take IDs
   when available. Video remains in XRScope's own storage. Verify saving and
   frame timing there. This switch controls participation in future trials.
   It does not shut down an independent XRScope process.
4. Inspect the timeline and the side of first contact. A partial attempt
   can lose contact before the hold. The planned speed stays fixed.
   Planning checks the selected motion and release at the nominal friction.
   Search and optimization penalize
   predicted tip-to-marker distances below 55 mm, center to center.
   Marker proximity, cylinder movement and mocap gaps during single-tip
   playback can affect the recorded data. They do not stop the force table.
5. **Edit force profile** shows all six motor targets in kgf. Drag
   a circle vertically or focus it and press ↑ or ↓ for 0.01 kgf steps.
   Click the graph to seek. The shaded hold has linked endpoints. Gray
   points protect preload. Dashed lines show the previous targets.
   **Gain ×** scales one tendon's active targets across the profile.
   For example, 0.80 reduces a 2 kgf pull to 1.6 kgf. Timing and start
   and return preload stay fixed. **Apply** stores the adjusted targets
   and resets the multipliers to 1.00 for the next edit.
   **Undo** or **Reset** discards edits. **Apply** updates the selected
   motor targets without simulating them. The preview and clearance estimates
   still describe the original motion. **Simulate** requests a fresh
   prediction. You can skip it or continue if it fails.
   Select **Done** to return. Replanning replaces manual edits.

   **Motion control** defaults to **Feedforward**. For a closed-loop run,
   choose **Tip tracking** and **Prepare tip tracking**. The selected twin
   simulates the current motor table, including edits. Scrub the green
   reference before starting. Prepare again after changing settings or forces.
   The Pi needs live markers at startup in this mode. During playback, missing
   frames and samples older than 80 ms fade corrections toward zero.
   The auxiliary sensor remains for labeling only.

   **Gain** scales the damped tip correction. **Max ± kgf** bounds each
   motor's correction. **Wrap ×** multiplies the gain as the last second
   of approach ends. Corrections fade out over the final second before release.
   The defaults are 0.45, 0.15 kgf and 0.30 respectively. These are twin
   test settings. A single marker cannot observe the full wrap.
   The job stores the reference and Jacobians. For each tracked command,
   `controls.jsonl` includes `nominal_kgf`, `correction_kgf`, `tip_error_mm`
   and `tip_age_s`. Missing feedback has null error and age.

   **Start** checks the controller after confirmation. For reviewed fixed
   profiles, verify the arm and cylinder placement yourself. Missing or
   frozen markers do not block playback. The controller ramps
   toward preload at up to 0.15 kgf/s for up to 5 seconds. Motion preflight
   requires stable loads of 0.10 ± 0.03 kgf per tendon. The test uses
   0–3.50 kgf targets per tendon with no combined target cap. New point trials
   take the native measured-force trip from `max_force_kgf` in root `pins.json`.
   Saved jobs retain their recorded trip. The rig ceiling does not establish
   a safe working load for the arm.
   Manually edited single-tip targets retain their timing even above the
   planner's 1 kgf/s ramp rate. Review the resulting slopes before starting.
   Automatic batches retain their ramp limits. Start and return stay at
   0.10 kgf. The force PID follows a fixed 60 Hz target table.
   Mocap records motion when available. It never changes the targets
   or the clock. The auxiliary sensor supplies labels only.
   Both the workstation and Pi must support `grab-cylinder/point-pid-1`.
6. Clear the area, keep the local stop available and confirm **Start
   physical motion**. Keep the page open. The live timeline shows estimated
   plan progress. **Release** requests a ramp to preload. **Stop** stops
   command renewal. The Pi also stops on loss of the operator heartbeat.
   Check the final readings and controller status before touching the arm.
7. **Recordings** shows measured runs even without a prediction. When a
   matching prediction is available, scrub to see
   the measured pink ball and blue predicted ball. Hold error is mean 3D
   distance, motion error is RMS at aligned command samples. The timeline
   shows progress in the plan. An interrupted replay opens near the closest
   marker pair and pauses at the last paired frame. Scrub farther to inspect
   the prediction. Gaps stay blank. One ball cannot verify a wrap.
   **Back to live** measures a new start. Each trial uses a fresh plan and
   session.

8. In **Experiment → Recordings**, open **•••** beside a recording and
   select **Use profile**. The planner reads the current rest and opens
   the saved force targets with their original timing. Keep the cylinder
   in place for a matched repeat. Review or edit the profile, then select
   **Done** and confirm **Start** when ready.

## Four one-sided R2 marker clips

The optional clip planner uses the [digital twin](../../digital-twin/README.md)
to check a whole batch and [stream-mocap](../../stream-mocap/README.md) to
measure the turns. The original single-tip workflow stays available with
the original setup. Only enable the clip workflow for the corresponding
physical mounts. The two offline examples below require the usual local
twin assets and open no devices.

~~~sh
.venv/bin/python research/grab-cylinder/collect_rig.py --rehearse --clip-demo -1
.venv/bin/python research/grab-cylinder/collect_rig.py --rehearse --clip-demo 1
~~~

### Print and fit

Use the local R2 link table at `numeric-rigidlink/assets/taper_arm_geometry_joint.csv`.
Run the following from the repository root to regenerate the plate, individual
STEP and STL solids, ring-only fit plate, peg coordinates and example setup
fields in `data/grab-cylinder/marker-kit-bevel/`.

~~~sh
uv run --no-project --python 3.12 --with cadquery==2.8.0 python research/grab-cylinder/marker_mount.py
~~~

Count links from the base, starting at 1. Identify each clip by the recessed
dots on the middle spoke next to the upright post. Print flat with
the raised peg up. The offline slice used P1S, 0.4 mm nozzle, PLA Basic,
0.16 mm layers, three walls and normal automatic build plate supports.
Inspect the horizontal posts. The snap fit has not been physically verified.

| Dots | Link | Motive body | Land OD (mm) | Clip ID (mm) | Lateral peg plane from base, straight R2 (mm) |
|---:|---:|---|---:|---:|---:|
| 1 | 3 | arm_L1 | 32.75 | 32.25 | 52.34 |
| 2 | 7 | arm_L2 | 26.56 | 26.26 | 120.60 |
| 3 | 11 | arm_L3 | 21.54 | 21.24 | 175.96 |
| 4 | 19 | arm_tip | 14.17 | 13.87 | 258.02 |

On link 3, relative to the first snap clip,
its bore decreases from 32.45 to 32.25 mm and its radial band width increases
from 1.95 to 2.15 mm. Both versions have a 17.20 mm band centerline radius,
the same axial thickness and the same nominal marker coordinates. Compare
the two on the same land with the drives off. Check that you can still
rotate the clip by hand and verify registration under the increased preload.

The thicker three-dot and four-dot clips keep their original bores and
nominal ball positions. The radial width is 1.60 mm on link 11 and 1.85 mm
on link 19. Replan with the updated dimensions before use.

Each rounded end extends past the widest part of the link and presses
inward locally. The middle opening stays clear for cylinder contact.
The CAD dimensions below refer to the unloaded clip. The jaw gap is the
shortest distance across its mouth. Band width is measured radially.

| Link | Plain ring gap (mm) | Current gap (mm) | Inward lip per side (mm) | Band width (mm) |
|---:|---:|---:|---:|---:|
| 3 | 31.67 | 29.05 | 0.24 | 2.15 |
| 7 | 25.66 | 23.83 | 0.20 | 1.85 |
| 11 | 20.78 | 19.93 | 0.16 | 1.60 |
| 19 | 13.62 | 12.78 | 0.12 | 1.85 |

**Try `R2-fit.3mf` first.** It contains the four bare bands, largest to
smallest by link order. With drives off and the arm supported, press the
band onto its cylindrical land. Stop if the ends crack, whiten or stay
spread. Check three motions separately. Pull gently across the opening,
slide along the link and turn about the axis. The jaws resist sideways
removal. Axial and rotational retention still depend on friction. Check that
the band holds its position but can be clocked by hand. If it slides, record
the link number and measured land diameter before changing the bore.

Repeat with the complete clips from `R2-plate.3mf`. The spokes change
stiffness and apply leverage. Check for creep and verify the ball coordinates
while mounted. A bare band passing the fit check cannot establish dynamic
retention. Replan old sequences to apply the larger clearance envelope,
which also covers the earlier plain rings.

**Check the four-dot clip before planning.** On the wide tip the dots are
between the upright post and the outer peg. On the original tip they are
between the ring and the upright post. Use the matching setup. New profiles
set `marker_clip.tip` to `wide`. Older profiles without this key use
`original`. Both the clearance check and the placement sheet use this
setting. When replacing the tip, redefine its Motive body, register again
and replan. The other three clips are unchanged.

Test the thinnest clip (19) first. It fits link 19, one before the terminal cap.
Slide it toward the distal edge of its cylindrical land with the flat print
face about 0.18 mm inside that edge. To clear the preceding link, the ring
is 1.44 mm high at the bore. Its base-facing surface rises at 45° from
7.55 to 8.19 mm radius to a 2.08 mm outer shoulder. The spoke roots are
also 2.08 mm high. Center the other clips on their
lands. The upright peg points toward the base. The middle lateral spoke
defines the direction to turn. The opening faces the opposite side.

Each body uses three lateral ball centers and one raised center. For either
nominal ball size all 16 possible three-ball subsets have distinct sets of
edge lengths and each triangle is scalene. Test identification in Motive
with one reflector obscured on each clip after assembly. The
2.4 mm posts project 3.2 mm and end in flat bonding faces. Attach the
reflectors separately. The nominal design assumes 3 mm spheres centered
1.5 mm beyond the peg ends. For 2 mm spheres seated on the ends, use
`--offset 1`. Measure the actual center offset. Verify retention, clocking
friction, flex and cable clearance with the arm supported and drives off.
Check marker identity and visibility through representative poses before
using a powered trial. A loose clip invalidates section roll measurements.

### Find the center and orientation from the balls

On the wide tip the three lateral balls sit at equal radius and unequal
angles (−39°, 0°, +53°). With equal seating, their circumcenter is the ring
center in the lateral peg plane. The raised ball marks the base side of
that plane. The closest tip pair is 23.41 mm apart with 2 mm balls or
24.05 mm with 3 mm balls seated on the peg ends. The other clips have
different lateral radii. Use the template fit below for all four stations.

Save one frame as a JSON object with one or more body names from the table.
Each value is a list of unordered ball XYZ positions in millimeters, in the
same coordinate frame. Run the following for the wide tip. Append
`--tip original` for the first print, including when using `--register`.

~~~sh
.venv/bin/python research/grab-cylinder/marker_mount.py --locate data/grab-cylinder/frame.json --offset 1.5
~~~

For each known station, `center_mm` is the ring axis at the lateral peg plane,
`normal` points toward the base and `front` points down the dotted spoke.
The remaining unit axis is `normal × front`. All outputs use the input
coordinate frame. The center differs from the distal link endpoint by the
CSV seat distance along the normal. Use all four balls whenever possible.
With one missing ball, the fit uses the remaining triangle and its known
station. Check `max_error_mm` and discard ambiguous fits. Three-ball fits
have less redundancy and are for inspection, not registration.

### Register once per rigid body

Define four independent rigid bodies. The clip frame origin is on the ring
axis at the height of the three lateral peg centers (1.28 mm above the print
face). +X follows the middle spoke, +Z points along the upright peg. The CSV
uses that frame. If Motive already uses exactly those pivots and axes, merge
the three fields from `setup-markers.json` into a copy of the measured setup.

Otherwise prepare a private JSON object keyed by the four body names in the
table. Each value is four arrays of three numbers, the ball centers **in that
rigid body's local frame in mm**, in any order. Use your measured offset.

~~~sh
.venv/bin/python research/grab-cylinder/marker_mount.py --register data/grab-cylinder/balls.json --offset 1.5
~~~

Merge the printed fields into the measured setup for `--profile`. They include
the rotated pivot-to-end offsets and the clip axes in the body frame. The
helper tests all 24 assignments with a proper rigid transform, rejecting
ambiguous fits and maximum residuals over 1 mm. Keep the calibration with
that body definition. Repeat if the Motive pivot, geometry or axes change.
Verify against the measured straight section centers. After rotating a clip
the recovered endpoint should remain stationary. Reconstruct link orientation
from the recorded clip frame by removing its planned local Z rotation. Retain
the measured opening error when estimating roll.

### Before each batch

1. In **Plan batch**, use **All goals** to find a shared clip setting.
   If that fails, select **Clockwise only** or **Counterclockwise only**.
   Each group takes a new snapshot and requires its own check and start.
2. Open **Clip placement** for the clock diagram. Look down from
   the base toward the tip with **Motor 0 at 12 o’clock** for every link.
   Verify that the registered model +X points toward Motor 0. The dashed
   line shows the measured middle spoke. Aim the dotted spoke along the
   solid arrow. The clock projects that spoke into the base plane. On a
   tilted link use the indicated CW or CCW turn about the link itself,
   looking from its base end. A vertical spoke has no clock heading.
   Adjust with drives off and hands clear before starting. Keep each
   setting for the whole batch.
3. Select **Check clips** for a fresh measurement and updated sheet without replanning.
   Reload the open sheet to see the correction. A tilt error calls for
   checking seating, tracking and rest fit. The
   workstation rechecks before equipment check and start. Pi preflight independently
   checks clock and tilt within 2°. A moved arm or cylinder may require a
   refresh and a new plan. The targets are saved under
   `geometry.clip_targets` in the job alongside the initial snapshot.

The search considers 24 angles per clip at 15° intervals. It retains a
current setting when feasible, checks every 240 Hz predicted frame against
the finite cylinder and other link envelopes, then tests clip pairs jointly.
The geometric screen covers the rim, ribs, posts and reflectors with spheres,
including ±2° clock error. It requires at least 15 mm nominal center spacing
and uses a configurable model clearance (0.5 mm minimum). When it finds no
common setting, the sheet warns and retains the measured mounting directions
for verification. It cannot guarantee physical clearance between samples or
account for model error, printing tolerances, clip slip, added mass, cables,
the tripod, other apparatus markers or camera occlusion. Verify the fit,
tracked motion and actual margins on the apparatus. Keep normal stops active.

## Register arm_cyl_r20

Run `.venv/bin/python research/grab-cylinder/cylinder_r20.py --spirob` to
identify the three balls without starting a simulation or controlling the arm.
The script matches pose and cloud by timestamp and checks the triangle against
the original Motive centroid pivot. The two side balls must be opposite each
other at the same axial station and the tip ball must be centered.

Measure from the orange tip face outward to the ball center. Supply that
distance with `--tip-offset-mm VALUE` and add
`--profile data/grab-cylinder/setup.json` to print a merged profile.
Save the JSON separately under data/grab-cylinder and use the collector's
`--profile` option. Repeat registration if the pivot or mount changes.
The positive axis points toward the single ball. The object is 180 mm long
with a 20 mm radius. Check registration against the fixture before live use.

Only the single-marker end is open for a pass around the cylinder. For a
vertical cylinder put the single marker up. A measured axis within 10° of
straight down triggers a setup error. The planner never swaps marker roles.

The R20 checks use cylinder coordinates throughout approach, hold and
release. The 45 mm radial guard extends from 20 mm tipward of the side
pair indefinitely toward the support. Links cannot cross the near/far
dividing plane beyond the mounting face even outside this guard. The
20 mm radial tip band starts 10 mm before the tip face and ends 10 mm
beyond the single ball center. It remains an exclusion for clip planning.

For single-tip **Deploy** and subsequent adaptations the band is a
preference. A near pass carries a penalty and the viewer reports clearance
to the padded mount. The hard check encloses the centered post and ball in
a sphere halfway between the face and marker center, with radius half
the offset plus 10 mm (14 mm for the assumed 8 mm offset). Each link
uses its larger end radius. The check includes the tip extension and an
allowance for motion between samples. Support exclusion and release
checks still apply. Verify the mounted ball and
post fit the assumed envelope before physical use.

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
   | `goals`, `rounds`, `speed` | Each goal is [winding ±1, axial mm from center, directed grab angle in degrees]. Following the arm from base to tip, 0° points toward the cylinder tip, 90° is perpendicular and 180° points toward the mount. Review older acute-angle goals before reuse. Speed from above zero through 1 scales the ramps. The slew limit can slow them further. |

4. Start at the normal relaxed preload with all six channels near 0.1 kgf.
   There is no automatic homing or initial straightening. Use one check on
   the prepared rig. From the workstation run

   ~~~sh
   grab --live --profile data/grab-cylinder/setup.json
   ~~~

   Optionally add `--video-dir /Volumes/DRIVE/FOLDER` for a second verified
   camera copy. The destination must already exist.

## Run one placement

Open http://127.0.0.1:17682/ in a WebGL browser on the workstation. Use
one tab. The [simulation preview](README.md) uses the same viewer with
physical commands disabled.

- **Refresh** reads mocap, reloads the profile and discards the previous plan.
  In physical mode the profile supplies the starting goals. **Find alternatives**
  previews nominal attempts. Selecting one copies its suggested goal into
  the active row. Edit the position, angle, winding, speed and rounds.
  **Add goal** copies the current row so you can adjust a second grasp.
- If the profile already specifies Pi cameras, **Setup & tracking** accepts
  the existing ROI options (four pixel values, `full` or `saved`).
  Keep the camera list empty for camera-free runs. XRKineScope recording
  is separate and is not triggered by this planner.
- **Plan batch** uses measured markers and the configured limits. The saved
  prediction includes releases and posture distances. Select a trial,
  rotate the model and scrub the timeline. Partial wraps remain attempts.
  Editing a goal invalidates the batch.
- **Check equipment** checks the auxiliary stream, mocap, configured
  recording and controller at rest. **Start batch** requires a successful
  check and explicit confirmation. The Pi rechecks the start. Keep the page
  open and foregrounded. Loss of browser heartbeat requests a stop.
  The time estimate excludes settling and transfer.
- **Release** requests a controlled return while feedback remains valid.
  **Stop** requests an immediate stop without recovery. Network controls
  depend on connectivity. Keep the local stop accessible. Verify loads
  and controller state locally after interruption.
- After completion and archive verification, reposition and **Refresh**.
  Stop the idle web server with Ctrl+C in the launch terminal.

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

For reviewed fixed force profiles, preflight requires stable preload within
0.03 kgf. The physical start can differ from the plan. Mocap records
independently and may be unavailable for the entire run. Cylinder
motion and tracking gaps do not interrupt playback. Release checks use
preload alone, so visually confirm release. A delayed command pauses profile
progress instead of skipping ahead. The command watchdog is 250 ms.

Predicted clearance, contact and release guide batch ranking and review.
Automatic batches require fresh load readings, stable preload within 0.03 kgf
and initial marker agreement within 6 mm. The
fixed cylinder must stay within 3 mm and 3° of the planned pose. At each
return, marker drift must be under 4 mm and loads back at preload for at
least 250 ms. A timeout, missing feedback, force or travel fault, overdue
command, or lost operator heartbeat stops the run. Native step bounds,
cumulative tightening limit, watchdog and overload protection remain active.
The cumulative cap applies across the entire batch. A stable marker reading
cannot prove that the physical cylinder has been released.

## Recordings and recovery

Open `data/grasp-planner/recordings.csv` for a chronological list of physical
attempts, newest first. Each folder in `recordings/` contains a working copy
of the raw files and the derived tables. Names include UTC start time, status
and session UUID. Equipment checks go in `checks/` and camera-only runs go
in `captures/`. External XRKineScope takes stay in their recording location.

The Pi writes under `data/staging/grab-UUID/`. After closing the streams,
the workstation uses [archive_staging.py](../../scripts/archive_staging.py)
to copy to a unique `data/archives/` folder, verify SHA-256 and remove only
unchanged closed files. Keep that archive intact. If the link fails, verify
controller status, residual loads and that all writers have closed. Use the
session key printed at launch, including its `grab-` prefix.

~~~sh
python3 scripts/archive_staging.py grab-UUID
.venv/bin/python research/grab-cylinder/index_session.py --import-archives
~~~

The archive includes the setup, 60 Hz target table, Pi settings, command
and measurement times, signed motor counts relative to session start, step
rates, mocap, auxiliary readings, optional camera streams, trial UUIDs, phase
boundaries, final readings and errors. `trials.jsonl` distinguishes completed,
partial and unstarted trials. A completed command sequence leaves the actual
grasp outcome unlabeled. Never treat tendon tension as measured contact force.

The workstation keeps profiles and predictions in `data/grasp-planner/plans/`
and derives `trials.csv` and `alignment.csv` inside each recording folder.
Alignment uses zero-based nearest rows and signed stream-minus-control time
differences in ms. Inspect large offsets and any missing readings before
labeling. Tension RMSE compares the sampled load at command issue to that
target and includes tracking delay. Offline test records stay under
`data/grasp-planner/rehearsals/`.
