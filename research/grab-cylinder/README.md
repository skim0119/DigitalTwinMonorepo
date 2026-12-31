# Cylinder grasp

The [digital twin](../../digital-twin/README.md) supplies the viewer, scene format,
virtual motors and mocap. [Rigid-link SpiRob](../../numeric-rigidlink/README.md)
supplies the arm geometry and VFP solver. [Plasticity estimation](../plasticity-estimation/README.md)
provides the fitted material law. The [physical experiment guide](RIG.md)
connects the workstation planner to the [Pi controller](../../control_core/README.md),
[stream-mocap](../../stream-mocap/README.md) and [XRKineScope](https://github.com/UIUC-Robotics/XRKineScope) for optional video.
The [frontend](frontend/) owns its Three.js viewer and React plan comparison.

## Experiment planning record

Every physical execution writes `planning.json` beside `job.json`, including
stopped attempts. The file uses schema `spirob.planning.v1`. Equipment checks
and camera-only captures do not create one.

- `trials[i].requested_goal` gives winding, axial position in mm and angle in
  degrees. The trial also carries the phase boundaries, prediction and edits.
- For planner selections, `trials[i].planning.search` preserves the simulation
  geometry, inputs, algorithm, ordered waypoints, candidate profiles and
  available search graph. The last waypoint is the simulated goal.
  `planning.selected_index` selects a zero-based candidate. Guided CEM also
  records sampled guide ramps, scores, random seeds and release searches.
  Manual profiles have no search. An inherited search describes the original
  plan before edits or retiming.
- `targets` is the full deployed table at `rate_hz` in motor order.
  `commands` contains only logged commands in issue order, including preload,
  feedback adjustments and recovery, even with the optional controls stream
  disabled. Each has a monotonic timestamp in ns, phase, trial ID, fractional
  sample when applicable, six targets in kgf and target rates in kgf/s.
  Use `controls.jsonl` for measured loads when enabled. Planned guide ramps
  use `guide_to_motor` to map each guide to its zero-based motor column.

## Planning from Python

Run from `research/grab-cylinder/` with the repository environment. Both the
browser and offline studies use [planning.py](planning.py). Given a simulation
configuration and geometry from an existing scene, plan one goal locally.

```python
import motion
import planning

cfg = dict(cfg, goals=[[-1, 0, 90]])  # winding, axial position (mm), angle (degrees)
result = planning.plan(cfg, geom)
for trial in result["trials"]:
    if trial["path_ok"] and trial["prediction"]["success"]:
        commands, boundaries = motion.motor_table(cfg, trial)
```

For guided CEM, call `planning.compute_grasp` for the final posture and
`planning.preview_waypoint` for intermediate shapes. Pass the ordered shapes
with the final grasp last in `cfg["waypoints"]`, then call
`planning.plan(cfg, geom, algorithm="guided_cem")`. Supply `server` for remote
twins and `progress` for status updates. These calls only simulate.

[Motion utilities](motion.py) validate and convert guide loads to motor order.
[The browser adapter](planner_web.py) owns requests, sessions, cancellation
and deployment. Recording requires the separate live workflow.

## Guided waypoints

In simulation, choose **Guided trajectory CEM**. Set **Position along axis**,
**Grab angle** and winding as viewed from the cylinder tip. The green line
updates from a geometric fit without simulating motor loads. The displayed
arc estimates winding between link centers, not verified contact. Open
`/?custom&guided_cem` for an upright R20 example or `/?guided_cem` for the
usual scene source. Select the desired machines in **Digital twin**.

The simulated grasp updates automatically after the geometry changes.
Changing the goal lets active simulation batches finish, skips the remaining
work for the old goal and keeps only the latest geometry for the next solve.
You can preview, save and reorder waypoints while it runs. The purple
outline appears without replacing your current pose. If simulation fails,
select **Retry grasp**. The solver starts each candidate in the displayed geometry and
varies the six constant tensions. It screens rotated inverse-static loads
and directional pulls, refines elite loads and checks up to eight finalists
for eight seconds each. It scores all 20 endpoint errors, contact position,
angle, winding, drift and overlap. Select **Start** (blue), **Geometry**
(green) or **Simulated** (purple) to inspect each posture. Start uses
the scene reference until simulation returns the preloaded shape.
A provisional grasp missed the hold check or the requested
position or angle. The full replay must match within 5 mm and 5°.

Adjust the six motor targets, choose **Preview shape**, then **Add waypoint**.
Each preview simulates the preceding poses from preload. Save up to five
intermediate shapes in travel order. Each stays visible in the 3D view in
the color of its row. Select a row to highlight its shape and edit it.
Editing the goal clears the old grasp and keeps the
intermediate shapes. Changing the cylinder clears them.

**Plan through poses** uses the selected winding.

[Guided trajectory CEM](guided_cem.py) optimizes one continuous approach
from preload through closure. Five six-tendon spline knots, duration and
closure fraction are free. The simulated grasp seeds the final pull.
With intermediate poses, eight of the 24 candidates use a separate
distribution initialized from the preview ramps. One reproduces the
entered sequence, and others vary closure and then all six loads and
timings. Scoring uses the resulting shapes. The search finds
the lowest total shape error over strictly ordered passage times before
the hold. It also scores duration, smoothness and early contact. There is
no required pause or exact intermediate match. With waypoints the planner
first checks eight ramps including the demonstration. It stops after a
verified replay within 10 mm RMS of every forward intermediate shape.
Each of up to five additional rounds
distributes 24 trajectories across the selected twins from a shared
preload. Six spline elites and three ramp elites update their respective
distributions. The search reserves one replay for the final shortlist.
Screening uses a 1.5 s
hold. Up to three finalists get an eight-second hold and release replay.

CEM uses the dynamic material model with contact enabled. The full replay
checks the signed wrap, stability, route, release and final shape within
5 mm RMS. A missed grasp remains labeled as an attempt.

With waypoints, CEM first checks a direct reversal. If the
grasp passes but unloading fails, release CEM resumes from the held state
for up to three rounds of 12 returns. It favors passing near the intermediate
shapes in reverse order. Up to two alternatives get full replays from preload.
Guided CEM saves stage times, first feasible and verified times, worker batches
and evaluation counts under `trials[].planning.search.timing` in `planning.json`.
Grasp computation is timed separately from trajectory planning.
Without intermediate shapes, all six tendons ramp directly to preload.
Every planned return ends at 0.10 kgf per tendon with time to settle.

**Explore search** shows candidate paths in two principal components
of either the 20 link endpoints or the six quantized motor targets. The
axes stay fixed while you step through the stages. Use the node menu to
inspect overlapping candidates. For CEM each path links the matched shapes
from a single rollout. The selected replay reports the passage times and
shape errors at full resolution. The graph ends before release.

## Offline study of automatic grasp position and pitch

The offline sweep can search both windings or restrict the search to one
direction viewed from the cylinder tip. A fixed direction
never falls back to the opposite winding. The planner searches from the same
preload using up to four different loaded references per direction. Seeded
holds guide the search. Only forward simulations with a stable wrap, clear
route and settled non-contact release count as successful paths.

Use `offline_sweep.py --generate CASES.json --free` with the plan inputs
below. Run the pool and summarize its directory as usual. Each placement
counts once across both directions. Each winding's `solutions` contains
the simulated paths in order. Each variant's `differences` compares it to
every preceding solution in that winding. For comparable grasps we require
at most 5 mm RMS displacement of the mean link positions over the last
hold second, 5 mm station difference and 5° pitch difference. We count a
change of at least 0.15 kgf RMS in the six mean hold commands or in 64
time-normalized approach samples separately. These are analysis thresholds
for commanded tensions. They do not establish physical repeatability or
exactly identical postures.

Run `offline_sweep.py --dataset RUN OUTPUT_JSONL` to replay the successful
paths locally from preload. Choose a new file under
`data/grasp-planner/analysis/` outside the run directory. The export contains
one family per successful placement and winding, including motor-order
command tables, hold shapes, predictions and pairwise differences. It stops
if a path or pair fails revalidation. Keep the pool logs for failed attempts.

## Parallel planning on Kole and Gulam

Run these commands from the repository root with both twin containers running.
[offline_pool.py](offline_pool.py) uses SSH to launch a temporary, isolated
worker on each host. Each planner gets one GPU by UUID and maintains its own
simulator state. All results stream to a new local directory. The arm, Pi and
mocap can stay off.

```sh
planner=research/grab-cylinder
out=data/grasp-planner/analysis
.venv/bin/python "$planner/offline_pool.py" tuneA --host kole --host gulam --tune 1 2 4 8 16
.venv/bin/python "$planner/offline_pool.py" --select "$out"/tuneA/*.jsonl
.venv/bin/python "$planner/offline_sweep.py" --generate "$out/base.json"
.venv/bin/python "$planner/offline_sweep.py" --generate "$out/wider.json" --wider
.venv/bin/python "$planner/offline_pool.py" baseA --tuned "$out/tuneA" --run "$out/base.json"
.venv/bin/python "$planner/offline_pool.py" widerA --tuned "$out/tuneA" --run "$out/wider.json"
.venv/bin/python "$planner/offline_sweep.py" --summary "$out/baseA"
.venv/bin/python "$planner/offline_sweep.py" --compare "$out/baseA" "$out/widerA"
```

The calibration runs repeated horizontal and upright R20 searches after
warmup. Each GPU must produce the same path and prediction on every repeat.
`--tuned` selects the highest measured plans per hour for each device, checks
the GPU order and fixes the number of independent planners for the sweep.
Each host takes a different subset of cases and feeds idle planners from a
shared queue. For a manual selection use `--host kole:16,1 --host gulam:16,1`
in place of `--tuned`. Device numbers follow `nvidia-smi` order.

Measured plans per hour for this workload on the four RTX 3060s

| Device | N=1 | N=2 | N=4 | N=8 | N=16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kole GPU 0 | 26.89 | 34.34 | 39.74 | 44.35 | **46.97** |
| Kole GPU 1 | **57.55** | 54.26 | 51.41 | 50.30 | 50.17 |
| Gulam GPU 0 | 46.35 | 45.15 | 43.87 | 46.00 | **47.57** |
| Gulam GPU 1 | **56.55** | 54.68 | 51.54 | 50.59 | 50.51 |

These are throughput choices for a backlog. At N=16 individual results can
take much longer. Gulam GPU 0 gained only 2.6% over N=1. Repeat calibration
after changing hardware or background load. The two benchmark grasps missed
the wrap, so campaigns with many verified holds can behave differently.

[offline_sweep.py](offline_sweep.py) generates 168 candidates across three
radii, 14 elevations from −90° through +90°, two placements and both
windings. The placements sample eight bearings, with paired poses at 74°
and 76°. Synthetic cases blocked at rest are listed and excluded. The goal
is the middle of a 180 mm cylinder at 90° pitch. Add `--plan JOB.json` to both
generation commands for each recorded cylinder center and axis. The sweep
uses the same simulated arm and marker guards for all radii. It does not
replay recorded commands. Use `--controls` on both generations for a separate
diagnostic set with off-center R20 goals and closer R40 and R60 placements.
These cases were chosen during development. Keep their results separate.

The offline coverage study first checks one or two complete counterbend
motions for nearby, nearly horizontal R20 and R40 barrels when the requested
winding follows the hanging arm. Only a fully verified result can finish
the search early. Otherwise it runs RRT + CEM and keeps a verified success.
After a miss it retries from preload with lateral entries, counterbends and
closing pulls oriented to the barrel. It evaluates the recovery population
on eight-second holds and reuses those traces for finalist ranking. Within
20° of vertical, R20 also gets five lateral entries with 10–14 seconds to
settle. The cylinder bearing defines the lateral entry direction.
For nearby wide barrels
the tree tries a stronger counterbend before closing.

If a valid wrap and release misses the goal by at most 15 mm and 15°,
the wider planner tries small changes to one closing tendon at a time.
Every candidate retains the approach and holds the adjusted closing load.
Only a full replay passing both the goal and release can replace the
original motion. Otherwise the result remains marked off target.

Sweeps use a direct return to preload and check the full motion and
release at 240 Hz.

Read the summary from left to right. **Held** tests a posture initialized
around the cylinder. **Wrap** requires more than 180° in the requested
direction and three or more loaded links throughout the final second of
the forward hold. **Path** also requires at most 2 mm drift, admissible
overlap and separation, a clear route and a settled release. **Goal** adds
initial approach clearance over 3 mm and tolerances of 5 mm and 5°.
Use `--partial` with `--summary` while jobs run. Comparisons require complete,
paired logs. Keep cases, logs and paths under `data/grasp-planner/analysis/`.

## Terminal posture study

Run `.venv/bin/python research/grab-cylinder/goal_sweep.py --host kole` for
horizontal R16 at −20, 0 and +20 mm crossed with 75°, 90° and 105° in both
directions. Use `--render FOLDER` to rebuild the PNG and CSV from saved JSON.
The sweep shares candidates across goals within each winding. The browser
searches one requested goal at a time. Helix seeds target station and pitch.
Held wraps take priority, followed by matching both tolerances (5 mm and 5°)
and minimizing normalized squared errors with drift and wrap preferences.
The best posture guides unwrapping and up to three distinct postures guide
forward scoring. The sweep tests loaded equilibrium only, without an approach.

[posture.py](posture.py) tests whether constant tendon loads can hold a wrap
around a fixed cylinder in the Newton/Warp VFP twin. This offline experiment
has no approach planner, marker hardware, motor controller or browser route.
It uses the same [solver](../../numeric-rigidlink/README.md) and
[remote worker](twin_compute.py) as the interactive planner.

Run from the repository root. The first two commands each print a new
directory under `data/grab-cylinder/`. Substitute the first directory for
`SEARCH` and the second for `AUDIT`.

```sh
.venv/bin/python research/grab-cylinder/posture.py --host kole --rounds 3
.venv/bin/python research/grab-cylinder/posture.py --host kole --audit SEARCH
.venv/bin/python research/grab-cylinder/render_posture.py AUDIT --video
```

Use `--host local` for CPU. Use the same `--cases` on both passes to select
a subset of `horizontal`, `inclined` and `upright`. The renderer expects a
pair for each case. The normalized axis points toward the free end. Looking
from that end and tracing the arm from base to tip, −1 is clockwise and
+1 is counterclockwise.

1. Fit tapered helical sections with several entry links and pitches.
   Bridge to the fixed base with exact link lengths and soft bend limits.
   Discard seeds with initial cylinder penetration or nonlocal overlap.
2. Seed the six tensions with a bounded inverse torque balance and with
   pulls oriented around the mean distal bend. The balance approximates
   elastic stiffness, guide routing, gravity and compressive reactions.
   Only the full dynamic twin decides whether contact survives.
3. Initialize zero velocity, straight plastic references, elastic strain
   equal to the seeded bend and zero transient history. Remove all geometric
   constraints except the real base and cylinder. Vary six constant tensions
   within the point experiment target ceiling, quantized in guide order.
   Verify the best eight candidates for 3.2 s and replay the winner separately.
4. The audit independently repeats the hold for 8 s alongside a zero-load
   control. From the loaded state, try three unloading patterns over five
   plateaus, retaining material history. Prefer admissible plateau windows
   and the closest progression to a linearly decreasing loaded arc. These
   are candidate states for future work. Zero loaded arc does not imply
   geometric clearance, and reversing the commands is not a validated approach.

A passing window requires more than 180° of signed contact arc, at least
three loaded side links at every 240 Hz sample, less than 0.6 mm penetration,
positive nonlocal separation and at most 2 mm of endpoint drift relative
to the final frame. Read the last second of the 8 s replay in `audit.hold`,
the entire 2.2–8 s window in `audit.sustained`, and the unloaded control in
`audit.passive`. The first seconds of relaxation are excluded. These tests
establish finite-time support in one simulated material state. They do not
certify static equilibrium, reachability, payload capacity or physical safety.

[render_posture.py](render_posture.py) writes `holds.png`, one image per
placement, `holds.csv` with six guide loads in kgf and, for audited pairs,
`unwrapping.png`. The optional `orbit.mp4` moves only the camera around the
simulated endpoint poses. Results and renderings stay outside Git.

## Archived horizontal R16 study

The following historical procedure uses the retired planner from commit
`e889838`. Use that revision to reproduce the original search. The current
renderer can still display saved motions.

[pathway.py](pathway.py) uses both of the audited horizontal poses above as
objectives. Only the backward search initializes wrapped joints. All forward
trials start straight with neutral material history and simulate the
90-command preload sequence ending at 0.10 kgf per tendon. The saved motion
starts at that instant.
This is an offline fixed-cylinder study. It has no hardware output.

```sh
.venv/bin/python research/grab-cylinder/pathway.py AUDIT --host kole --rounds 4
.venv/bin/python research/grab-cylinder/pathway.py AUDIT --host kole --polish PATHS --signs 1 -1 --rounds 0
.venv/bin/python research/grab-cylinder/render_path.py REFINED --video --compare PREVIOUS_REFINED
```

Use the first printed directory for `PATHS` and the second for `REFINED`.
The optional second pass changes the upper approach heading and dwell
around peak contact. If overlap peaks during closure or hold, it varies
the sliding and holding loads independently while preserving the entry.
For the lower approach it tests lighter closing tensions.
It screens 32 variants per direction, checks six finalists,
and replays independently. Every variant starts from rest. Both output
directories can be rendered with [render_path.py](render_path.py).
Omit `--compare PREVIOUS_REFINED` for a standalone run. The optional
comparison checks the start and target and writes a matched-view PNG
and a CSV including both passes. Keep the first-pass directories accessible.
The movie and `final.png` compare
the two replays at the same elapsed time. The camera zooms during the hold.
The shorter side freezes when complete. The plot shows the signed arc in
the requested direction, with a line at 180°. A loaded arc spans the first
and last loaded side contacts. Links in between can have gaps. The
`sequence.png` strip looks along the axis, so motion toward the camera
appears foreshortened. Continuous wrap time in `summary.csv` counts
consecutive frames ending at the last frame with a loaded arc over
180° and at least three loaded links. The path check is separate.

1. Open each saved grasp with antagonist pulls and test reclosure. Keep
   four reference poses from the best branch. Plastic history stays in
   that branch. The forward planner uses only the geometry as guidance.
2. Search a two-level tree of motion primitives tailored to the R16
   fixture. Clockwise routes sweep toward the +X free end and over the
   barrel. Counterclockwise routes slide underneath. Rank prefixes by
   elapsed time, separation and estimated distance to the reference
   poses. At first loaded contact in the chosen winding, 90° and 180°,
   compare axial location, radial distance and shortest circumferential
   arc to each target link. The weights emphasize near-surface links and
   increase toward closure, allowing sliding past the free end. Unreached
   stages use the last frame and a winding deficit. Expand the best four
   with six closures each. This bounded
   best-first search has no optimality or completeness guarantee.
3. Use diagonal cross-entropy optimization with local perturbations of
   elite trajectories. The knots are six guide loads in kgf plus minimum
   duration in seconds. [path_rollout.py](path_rollout.py) extends each
   segment for individual slew limits and quantizes the loads at 60 Hz.
   It applies the delayed motor model at 240 Hz for forward trials.
   Each worker caches up to 160 blocks of 640 ticks, including all five
   material and joint state arrays, poses and loads. Keys cover the scene,
   fit, initial state and full prefix of applied loads. Each branch expands
   its own command history before reuse, so pending motor commands remain
   specific to that branch. A new scene or initial state clears the cache.
4. Simulate eight seconds of constant final loads on ten finalists.
   Replay the winner from the motor table without checkpoints. Compare
   sampled endpoints and contact metrics with the batched trajectory and all
   five initial state arrays across directions. A pass uses the terminal
   study's final-second criteria and additionally checks penetration
   and nonlocal separation over the entire forward path.

The per-direction `result` JSON includes guide knots, timing by stage
and the RMS distance in mm across the twenty final link endpoints from
the reference grasp. An attempt is saved even when no candidate passes.
The `motion` NPZ contains the 240 Hz poses, loads, contacts, guide inputs,
initial state and reference shapes. The local wall time includes SSH,
worker computation, transfer, scoring and verification. Worker time is
a subset. The log's `saved_ticks` counts skipped candidate steps before
batch padding. This fraction is not a wall-clock speedup. Add both passes
for end-to-end planning time. Rendering and
discovery of the terminal targets are separate.

## Interactive simulation

Build the frontend on the laptop from the repository root with Node 22.12+
and start the Python server.

```sh
npm ci --prefix research/grab-cylinder/frontend
npm run build --prefix research/grab-cylinder/frontend
.venv/bin/python research/grab-cylinder/collect_rig.py --gui
```

Restart any server launched before the frontend migration. For UI development,
run `npm run dev --prefix research/grab-cylinder/frontend` in a second terminal
and reload the Python server URL after each rebuild. The server serves the
compiled files from `frontend/dist` alongside the experiment API.
Use `npm run build` in `frontend/` to type-check before shipping changes.

Open http://127.0.0.1:17682/ on the same laptop. No motors or recordings
are enabled. This mode uses live mocap from spirob for the cylinder and base.
With an empty cylinder profile it recognizes the R20 marker triangle on
each refresh and assumes an 8 mm tip offset. Supply a measured profile
using `--profile` to override that estimate.

### Choose where simulations run

Open **Twin** in the header. After a successful startup snapshot the planner
tests `kole`. In Offline mode you can test hosts directly. To add a trusted host, select
**+ Add machine**, enter its SSH alias, hostname or IPv4 address and press
**Test**. A gray light means untested, amber means testing, green means
ready and red means the last check failed. The browser remembers tested
addresses. Tests send planner code and calibration fits over SSH.

**Plan this goal** shares the selected winding across all enabled machines.
The coordinator queues groups of posture candidates, then groups of paths
including the extended holds and releases. Each host takes another group as
soon as it finishes. A disconnected host's work returns to the queue.
Inside each worker, two persistent GPU processes can pull groups from the
same population. Even small finalist sets use both devices. A single
trajectory stays on one device. Candidates keep their original order for
ranking. Each optimization generation waits for its own scores before
choosing the next population. For a two-direction request, the machines
are divided between directions.

During a search the progress panel shows total GPU utilization and, when
available, planner process SM activity sampled by [gpu_monitor.py](gpu_monitor.py)
using NVIDIA's process monitor. The total includes the viewer and other
programs. The two percentages have different sampling windows. Missing
telemetry does not stop the search. Local CPU workers have no GPU readout.
Allow several minutes
per direction on kole. CPU-only searches can take considerably longer.
For a new host, start the same [digital twin](../../digital-twin/README.md)
with matching solver files, model, geometry and calibration inputs. Test each
physical machine once under a single SSH alias.

[The launcher](twin_compute.py) requires noninteractive SSH with a known
host key, `flock`, Docker GPU access and `nvidia-smi`. It discovers one running
Compose service labeled `com.docker.compose.service=twin` with a
`/repo/numeric-rigidlink` mount. Project and container names can vary.
If multiple twins match, the launcher stops before choosing an image or mounts.
A single GPU runs the whole search. With two
or more GPUs, the worker uses the second GPU reported by `nvidia-smi` as
primary and the first as helper. Both are selected by UUID.
**Test** or the first simulation starts one [persistent worker](worker_service.py)
per SSH account. After the first successful test it warms up Warp while
you set the goal. An immediate plan may still wait for compilation.

The worker accepts one request at a time through a private Unix socket
inside a network-isolated container with read-only twin mounts. SSH sends
the code and fit overlays once. Each plan checks the shared inputs and
simulates the requested geometry and motion again. Reopening the browser
or restarting the laptop server reuses the worker. A changed source bundle,
fit, shared fingerprint or viewer container replaces it between requests.
Restart older laptop servers once to load the new launcher.

To free GPU memory when idle, run `ssh kole 'docker stop spirob-planner-$(id -u)'`.
The next test or plan starts the worker again. The viewer stays running.

### Custom cylinder · offline

Turn on **Offline** beside **Refresh**, or open
[the offline editor](http://127.0.0.1:17682/?custom) after starting the
local server. This link skips the initial mocap request. The first edit
after a refresh starts from the measured cylinder. **Use last mocap** restores
that placement while the page stays open. The browser remembers the last
custom parameters and switch position across reloads.

If startup or **Refresh** cannot read the base and cylinder, the planner
switches to **Offline** automatically. Check **Setup & tracking** for the
reason. Click **Refresh** or turn **Offline** off to retry mocap. Automatic fallback retries
on reload too. Experiment checks and runs never substitute simulated data.

- Set the center in mm relative to the arm base in the twin frame. Z is up.
  Azimuth runs from +X toward +Y. Elevation is measured from horizontal,
  with +90° placing the single marker on top. Enter radius and length in mm.
- Open **Marker placement** to move the side pair inward from the mounting
  face and set the single ball's outward offset from the tip face. The
  available goal interval ends 10 mm before the tip face and begins 20 mm
  beyond the pair. The displayed usable length is geometric, not a reach test.
  The side balls are modeled opposite each other 7 mm beyond the surface.
  Roll changes their appearance. Clearance uses the entire mounting band,
  with a radial guard 25 mm beyond the surface. Camera visibility is not modeled.
- Choose a winding and select **Plan this goal**. Editing the geometry clears
  the candidates. Offline mode
  disables Refresh and physical actions, including on a live server.
  Turn it off and press **Refresh** for a new measured snapshot.

### Comparing approaches

Choose **Kinodynamic RRT + CEM** (default) for autonomous approaches or
**Guided trajectory CEM** to specify intermediate shapes. Both planners
use a simulated terminal posture and check the full motion and release.
Recent runs show the algorithm and restore it on selection.
Restart the Python server and reload after rebuilding the frontend.

[RRT](rrt.py) seeds the tree with clear prefixes from eight oriented
approaches. Five batches each sample five queries biased toward the target
shape and a 200° signed wrap. Nearest-node distance combines link RMS,
tip distance and winding arc length in mm. Each expansion simulates two
tendon ramps and ranks valid endpoints by distance plus action cost. Nodes retain their own
command histories, even when they reach similar shapes. Up to eight
finalists get an eight-second hold before release. A failed search
within this budget does not establish that the goal is unreachable.

**Kinodynamic RRT + CEM** penalizes changes in commanded tendon tension during
the approach. It sums absolute changes across all six quantized channels
from preload and charges twice for travel beyond the net change. Constant
holds add no cost. The preset uses `Budget(action_weight=1)`, equivalent to
1 mm per kgf when choosing extensions and finalists and one score point
per kgf when ranking CEM candidates and extended holds. Goal matches,
held wraps, admissibility and winding take priority in hold ranking.
The full motion checks stay unchanged.

The planner screens the
eight best approaches with a two-second hold, then draws up to two more
populations of 16 closing ramps from the four best candidates. Each ramp
keeps its own approach history. A matching short hold ends refinement early.
The original top approach stays in the eight-second hold comparison.
Unguided planners ramp all six tendons directly to preload after the hold.

RRT workers cache the full simulator state at motor knot boundaries.
A branch can reuse a prefix only when the starting material state, scene,
solver settings and expanded delayed forces agree. A cold worker replays
the missing history.

To compare the planners offline, use a saved JSON pair of configuration
and geometry. From this directory, run each strategy in a fresh process
with the same zero-based goal index and a new output directory.

```sh
for algorithm in rrt rrt_cem; do
  ../../.venv/bin/python benchmark_planners.py "$SCENE" "$OUT/$algorithm.json" \
    --goal 0 --algorithm "$algorithm"
done
../../.venv/bin/python benchmark_planners.py "$SCENE" "$OUT/blocks.json" \
  --goal 0 --algorithm rrt --blocks
```

Keep outputs under `data/grasp-planner/analysis/`. Omit `--host` for local
simulation or repeat it for multiple twin hosts. Compare elapsed time,
verified wrap, goal match, release readiness and action cost together.
Saved ticks measure skipped integration work, not elapsed time.

Register autonomous searches in [`planning.AUTONOMOUS`](planning.py).
The [browser menu](planner_web.py) lists interactive options separately.
Use `study.run` to simulate
batches of guide-load knots and `study.release` to evaluate the selected
path including its final hold. The browser reads the choices from `/info`.

**Target posture** toggles a translucent purple arm at the preferred
tendon-supported endpoint. Blue shows the forward simulation. The green
ring is the requested grasp. A stable endpoint found in isolation can be
unreachable from the chosen rest.

Forward search and verification both apply the 60 Hz motor-order table
through the delayed 240 Hz force model after the same preload history.
Live previews use deployed VFP and a tip-fitted rest when available.
**Setup & tracking** identifies nominal fallback. Physical playback needs
a measured plan. A single tip does not uniquely determine internal curvature.

For a horizontal R16 study, run `replay_check.py FOLDER` on the output of
`pathway.py`. Each replay JSON distinguishes the final target error from
the full-trajectory motor replay error and CPU versus GPU differences.
RMS distances use all 20 link endpoints in millimetres.

1. **Refresh** captures the placement. Set position, directed angle,
   winding and speed and use **Plan this goal**.
2. [The planner](planning.py) searches a fresh terminal posture,
   uses it for guidance, then runs the forward
   motion search and refinement described above. The R16 primitive headings
   rotate with the barrel bearing. Other placements and material fits need
   validation. The geometric goal biases ranking, with winding first.
3. **Compare plans** shows the predicted loaded span and winding. Inspect
   approach, hold and release on the timeline. An **Attempt** can miss the
   requested wrap or a clearance, overlap or release check. A simulated
   wrap requires over 180° and three loaded links throughout the last
   second of the hold. It need not match the requested location and angle.
4. Select a measured row and use **Deploy**. Planning already prepared the
   motor-order table and checked its 240 Hz prediction, including release.
   Deploy opens that selection in memory without another simulation or
   hardware request. A failed physical check opens an editable draft.
   **Apply** updates the selected commands without another simulation.
   The preview shows the original motion. A draft stays a draft.
   **Start** saves the selected prediction and checks the live rig against the
   planned setup before playback. Speed changes require a new search.
   Custom placements cannot deploy.

The older discovery, refinement and MPC functions remain available to
benchmark scripts and legacy API clients. The browser includes optimization
in the search. It does not apply MPC corrections during deployment.

## Physical collection · Work in progress

Run the simulated rehearsal without connecting to any devices. For live use,
start with [setup, limits, calibration and the operator controls](RIG.md).
The collector requires an explicit live launch and a selected batch.

~~~sh
.venv/bin/python research/grab-cylinder/collect_rig.py --rehearse
~~~

## Repeat a goal at preload

Run the independent prediction and execution twins without a camera, network
service or operator. The fixed cylinder in [opposite.py](opposite.py) has a
10 mm radius, a length of 170 mm and a 20° tilt. This demo exercises one
placement. It uses the dynamic VFP model deployed on Kole.

```sh
.venv/bin/python research/grab-cylinder/batch.py --rounds 2
```

The default order is A, B, A, B. Supply repeated `--goal WINDING AXIAL_MM
ANGLE_DEG` arguments to change the goal list. The planning seeds are specific
to this scene. The planner uses numerical search alone. All decisions for
the motor timeline are complete before the separate execution begins.

| Goal | Winding from positive cylinder axis | Axial position | Angle to axis |
|---|---|---:|---:|
| A | Clockwise (−1) | +42 mm | 72° |
| B | Counterclockwise (+1) | +28 mm | 75° |

For each frame of the one-second hold, take the section of the arm from
the first to the last loaded side contact. Average link midpoint heights
in the cylinder frame and directed link tangent angles to its axis, weighting
by link length. Then average these over time. Zero height is at the center.
The angle approaches 90° for a perpendicular grasp. The separate wrap
angle measures how far the arm goes around the cylinder.

New predictions and trial indexes record `angle_convention=directed_0_180`.
Older predictions used acute link angles (`acute_0_90`). To compare them,
recompute from the original link geometry. A single acute average loses
direction information. Review saved profile goals before reusing them.

Each goal gets a new search from the predicted material history. Between
holds the optimizer jointly chooses the release counterbend and the next
approach. It blends out of the closing tension, returns all six tendons
to 0.1 kgf and waits one second. The following trial begins directly from
that resting shape. The final release favors a resting tip near vertical.
The optimizer samples batches of 80 trajectories, updates the distribution
using the top ten and checks finalists at 240 Hz across three friction
values. It keeps feasible attempts even if the posture misses its goal.

The execution twin starts independently and retains all history between
trials. By default the friction is 0.75% higher, the six effort gains have
up to 2% fixed error and 0.4% sinusoidal drift, and simulated tension and
marker readings have 0.01 N and 0.15 mm noise standard deviations.
These are illustrative perturbations. The 60 Hz virtual servo estimates
per-tendon gain from delayed tension samples. Contact labels and markers
are logged separately. Use `--noise 0` for exact replay or change
`--execution-seed` independently of the planner seed.

Success requires the requested winding throughout the hold, over 180° of
wrap, at least three loaded links, errors within 5 mm and 5°, over 3 mm
clearance in the first 0.9 s, the study overlap and separation checks, and
a clear return to preload. The last half second must have over 5 mm gap and
no normal reactions. Marker displacement from the endpoint must stay within
4 mm over the last quarter second. These are simulation study criteria.

The printed session directory contains the scene, trial UUIDs, predictions,
outcomes and pairwise final posture distances in `batch.json`, motor and
sensor traces in `control.npz` and the executed geometry and contact labels
in `execution.npz`. Frame boundaries are zero-based 60 Hz indices with an
exclusive stop. Poses and forces use 240 Hz. The fixed-cylinder experiment
tests wrapping and release. It cannot establish lifting capacity.

### Render the executed motion

Use the printed directory, or a locally verified copy from Kole. The renderer
reads the executed link poses and the cylinder scene. It uses the twin's
tapered link profiles, a C++17 offscreen renderer, Pillow and FFmpeg with
libx264. The two videos show the same simulation at real-time speed. No
webcam, GPU context, remote connection or trained model is required.

```sh
session=data/grab-cylinder/SESSION
.venv/bin/python research/grab-cylinder/render_batch.py "$session"
.venv/bin/python research/grab-cylinder/render_batch.py "$session" --orbit
.venv/bin/python research/grab-cylinder/render_batch.py "$session" --stills
```

`grasp.mp4` pairs a fixed overview with a view down the cylinder axis.
`orbit.mp4` uses a single moving view. Both are 1920 × 1080 at 60 fps.
`--stills` renders the midpoint of each hold as a 3840 × 2160 PNG.
The views are framed for the inclined demo cylinder. The small end bevel,
mount and tendon lines are visual details and have no effect on contact.
The older Viser study archives below use a different command format.

### Collection status

The [browser collector](RIG.md) supports a registered marker snapshot, goal
selection, repeated searches, integrated release, synchronized recording and
verified archiving. The independent noisy twin above remains the source for
the presentation videos. The initial material estimate, tracking performance
and actual grasp outcomes still require hardware validation. A web gallery
and online state estimation remain future work.

## Grab again from the released shape

Use the same inclined cylinder as in the opposite winding demo below. Generate
two continuous runs, starting clockwise and counterclockwise. Each run alternates
direction. The arm unloads for two seconds between grabs. Only a new run resets
the arm. The optional benchmark also compares both directions from 29 histories.

```sh
.venv/bin/python research/grab-cylinder/rest_demo.py --cycles 6 --benchmark
python3 research/grab-cylinder/launch.py --archive data/grab-cylinder/SESSION
```

In Viser, choose **Play all runs** or select a starting direction. **Move clear**
means the arm is correcting its residual bend before the approach. Red points
show loaded side contacts. Each run replays a precomputed motor timeline.
Planning time is recorded separately and the simulation clock stops during
search. Exit the study before launching a different archive.

[The planner](rest.py) checks unloaded motors, a drained command queue, at most
3 mm of marker drift over the last 250 ms and over 5 mm of barrel clearance.
It tries the original commands on copies of the current arm. If necessary,
cross-entropy search varies the strength, azimuth and dwell of a preparatory
bend and the three approach and closing vectors. The measured tip offset
seeds the search. The planner can skip the bend. The original active
unwind stays fixed. Each search tests up to six batches of 64 candidates
with up to three seeds, favoring a 10° margin over the half turn.

Require over 3 mm clearance through the preparatory motion and the first
0.9 s of approach. For the next stages require the requested signed turn
over 180° with at least three loaded links for the full second of hold, the
usual overlap and separation checks, and release. The continuous runs carry
three independent copies of the complete history at 240, 480 and 960 Hz.
All three must pass before accepting a move. An exhausted search stops the
run. The planner uses the simulated material and friction history. Four
marker positions alone do not determine that state on a physical arm.

`benchmark.json` compares fixed and planned actions at 240 Hz from identical
states. `histories.npz` contains the preceding motor commands for each state.
These include an unbent arm, either release after 2 or 30 seconds, 16 single
bends and eight seeded pairs of bends. To reproduce a successful row in
Gymnasium, use the same study directory printed by the first command.

```python
import json
from pathlib import Path
import numpy as np
from gym_env import CylinderGraspEnv
from opposite import case
from task import encode

folder = Path("data/grab-cylinder/SESSION")
rows = json.loads((folder / "benchmark.json").read_text())
row = next(r for r in rows if r["name"] == "release_-1_2" and r["sign"] == 1)
move = row["planned"]["move"]
env = CylinderGraspEnv(case(), unwind=True)
with np.load(folder / "histories.npz") as histories:
    obs, info = env.reset(options=dict(history_steps=histories[row["name"]],
                                       clear=move["clear"], winding=row["sign"]))
for action in encode(move["vectors"]):
    obs, reward, done, truncated, info = env.step(action)
assert info["is_success"]
```

The reset replays the requested history and optional clearing pulse. It
returns the resulting markers and reports the pre-pulse rest shape in
`info["rest"]`. The four grasp actions then run on that same arm.

## Demonstrate opposite winding directions

Run [opposite.py](opposite.py) to verify just two trajectories for a fixed
cylinder of radius 10 mm and length 170 mm. Its center is (50, 55, −100) mm.
The local Z axis tilts 20° from vertical toward an azimuth of 40°. These
settings were selected to leave space for the straight arm on reset and allow
the tip to cross behind the cylinder from either side.

```sh
.venv/bin/python research/grab-cylinder/opposite.py
python3 research/grab-cylinder/launch.py --archive data/grab-cylinder/SESSION
```

Replace `SESSION` with the directory name printed by the first command.
In the viewer choose **Look down cylinder**, then **Play all approaches**.
**Show full arm** restores the oblique view. As seen from the positive end
of the cylinder axis, the signed angle follows the arm from the first to
the last loaded side contact in link order. Unwrap around the intervening
links. Every timestep of the hold must exceed +180° for counterclockwise
or stay below −180° for clockwise. Both examples also pass the standard
release test at 240, 480 and 960 Hz. The angle can span gaps between contacts.
Lifting capacity remains untested.

The pair uses the same initial material state and the same opening action.
After the hold, the fourth bend replaces the closing command over 1 s,
stays constant to 5.15 s and unloads to the baseline at 5.85 s. This
earlier counterbend frees the arm from the inclined barrel. Set
`unwind=book.unwind` when replaying an archive in the Gymnasium task.
The demo exports two traces with the matching scene, archive and episodes.
It does not start a collection run.

## Compare grasps on Kole

Open the [shared viewer](https://kole.mechse.illinois.edu:8443/). In **Cylinder
grasp**, choose **Play all approaches** or start from **End A**, **Middle** or
**End B**. Each run starts from the same unloaded arm state. The labels refer
to the first sustained contact along the cylinder's axis. End A is toward
negative local Z. The three approaches can produce similar final wraps.

**Exit study to twin controls** restores the standard simulator and leaves
the cylinder in place. The study reserves virtual motors and blocks experiment
uploads and manual control. It exits after five minutes without a connected
viewer. Standard deployment removes the study override.

## Collect one cylinder

Use Python 3.11, the [numerical dependencies](../../numeric-rigidlink/requirements.txt)
and the [provisioned VFP fit](../../digital-twin/README.md#switch-arm-models).
The optional marker clip screening tool still requires C++17.
Run from the repository root. Only the Gymnasium interface needs the extra
package in [requirements.txt](requirements.txt).

```sh
uv pip install --python .venv/bin/python -r research/grab-cylinder/requirements.txt
.venv/bin/python research/grab-cylinder/collect.py
.venv/bin/python research/grab-cylinder/collect.py --scene path/to/scene.json
```

The default scene uses seed 47, selected from an underhand approach sector.
[collect.py](collect.py) prints its new private directory under
`data/grab-cylinder/`. Its own `--seed` controls the search. Supply a twin
scene with one contact-enabled cylinder to change the target. The planner
starts a fresh archive for each pose and size. No learned weights are needed.

On a host with a running Docker twin, the collector can use the same image,
mounts and provisioned fit without touching the viewer. The following command
adds one writable output directory to a separate offline container.

```sh
mkdir -p data/grab-cylinder
viewer=$(docker compose -f digital-twin/compose.yaml ps -q twin)
image=$(docker inspect -f '{{.Image}}' "$viewer")
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --volumes-from "$viewer:ro" \
  --mount "type=bind,source=$PWD/data/grab-cylinder,target=/repo/data/grab-cylinder" \
  --entrypoint python "$image" -Bu /repo/research/grab-cylinder/collect.py
```

For playback, set `session` to the host directory of a completed collection.
Save any current scene or replay first. The launcher checks that the twin is
idle or has finished the previous study and recreates the services with
their existing images and ports.

```sh
session=data/grab-cylinder/SESSION
python3 research/grab-cylinder/launch.py --archive "$session"
```

Without `--archive` the launcher plays the original example twice and pauses
on the third hold. Choose **Continue to release** or **Replay grasp and release**.

## How the search preserves choices

Each episode specifies a bend in the base XY plane at 0.9, 1.55 and 2.15 s.
Each vector pulls up to two adjacent guides above the simulated baseline.
The arm holds the last command to 3.4 s and unloads by 6.5 s. An optional
fourth action can add a counterbend during release. Collection uses passive
release. Each trajectory starts with reset material memory and retains that
memory across the entire motion.

The collector uses MAP-Elites, a quality-diversity search. It evaluates five
batches of 384 dynamic trials at 240 Hz by default.

1. Sample bends around the cylinder bearing, including sweeps across the
   bearing. Keep all simulation results, including misses.
2. Check sustained enclosure and release. Label the first link to bear over
   0.08 N if it stays in side contact for 50 ms. Divide the cylinder into
   three equal thirds by this contact's axial position. Pair that third with
   the guide carrying the greatest integrated tension in the first 0.9 s.
3. Rank only within each of the 18 possible combinations. Favor more loaded
   links and a larger minimum arc up to 200°. Penalize high peak tendon
   tension, high tip speed and holds close to the caps. Keep six candidates
   per combination. When there are winners, draw three quarters of the next
   batch by uniformly selecting occupied combinations and perturbing their
   best motions. The remaining quarter explores new motions.
4. Test ranked candidates again at 480 and 960 Hz. Keep the first per
   combination that still passes with the same first link, third and guide.
   For the viewer choose one per occupied third, preferring distinct guides.

This separates where the arm first touches from how it gets there. A strong
middle grasp cannot displace an end grasp. The search can leave combinations
empty. A match counts as a distinct approach, without implying a different
winding direction, different stable equilibrium or independent test of
generalization.

## Train or replay in Gymnasium

[Gymnasium](gym_env.py) exposes a four-step, partially observed control task.
Use the same `session` directory as above. The following example samples
a verified sequence and checks it against the environment.

```sh
PYTHONPATH=research/grab-cylinder .venv/bin/python - "$session" <<'PY'
import sys
import numpy as np
from gym_env import CylinderGraspEnv
from repertoire import Repertoire

book = Repertoire(sys.argv[1])
batch = book.sample(np.random.default_rng(9), 1)
env = CylinderGraspEnv(book.target, unwind=book.unwind)
obs, info = env.reset(options=dict(goal=batch["zone"][0], guide=batch["guide"][0]))
for action in batch["actions"][0]:
    obs, reward, terminated, truncated, info = env.step(action)
print(info["is_success"], info["touch_mm"], info["min_span_deg"])
PY
```

- `reset(options={"target": asset})` sets one known cylinder. Use
  `CylinderGraspEnv(randomize=True)` to sample the sector on each seeded reset.
  Goal codes 0, 1 and 2 mean A, middle and B. The default −1 accepts any
  grasp. Guide numbers are 1–6 in angular order, with 0 for any guide.
- `step([x, y])` takes a normalized XY vector. The unit disk maps to 33,
  43, 49 or 24 N of bend magnitude by phase. The corners of the action box
  project onto that disk. Decision times are 0, 0.9, 1.55 and 3.4 s.
  Only the last action controls release. Zero requests passive opening.
- Observations contain the cylinder center (3, m), unit axis (3), radius
  and length (2, m), four true simulated marker endpoints (12, m), six
  simulated tendon loads (6, N), phase fraction (1), desired third (3)
  and desired guide (6). Both goals use one-hot encoding or zeros for any.
  Contact reactions and hidden material states stay outside the observation.
- The first three rewards sum a proximity term up to 0.1 and an arc term up
  to 0.2 each. Terminal reward is +1 for a matching success, 0 for a different
  successful approach and −1 for failure. `info["success"]` reports the
  physical test in simulation. `info["is_success"]` includes goal matching.
- [Repertoire.sample](repertoire.py) draws uniformly over available thirds,
  then available guides, then whole successful episodes. Set `elite=False`
  to include labeled 240 Hz successes. The sampler relabels goals from the
  trajectory that actually occurred. Keep this goal fixed for all four
  decisions when training or executing a policy. Averaging competing first
  actions can erase a sweep. Split evaluation by cylinder pose before
  sampling if testing transfer.

## Private data layout

| File | Contents |
|---|---|
| `scene.json`, `settings.json` | Pose, dimensions, search seed, model fingerprint, index mapping and sample rates |
| `episodes.npz` | Arrays of observations [N, 5, 36], actions [N, 4, 2], rewards [N, 4], success, zone, guide and elite flags |
| `episodes.jsonl` | One row per attempt, including metrics, actions and zero-based episode ID. A zone of −1 means missing or unstable first side contact |
| `motion-*.npz` | One batch per file with episode IDs, time, 60 Hz marker positions in m, motor positions in steps, guide tensions and modeled link reactions in N, and arc in degrees |
| `refinement.jsonl`, `archive.json` | Higher rate checks, selected policies and viewer examples |
| `trial-*.npz` | Full 240 Hz state, contact and command traces for the viewer examples |

The fraction of successful attempts describes an adaptive collection run on
one known pose. It cannot estimate the success rate on unseen cylinders.
Different machines may disagree on borderline contact transitions.

## Single-plan references

```sh
.venv/bin/python research/grab-cylinder/run.py
.venv/bin/python research/grab-cylinder/run.py --slow
.venv/bin/python research/grab-cylinder/run.py --search
.venv/bin/python research/grab-cylinder/run.py --radius-mm 15.25
.venv/bin/python research/grab-cylinder/run.py --radius-mm 19.25
.venv/bin/python research/grab-cylinder/sensitivity.py
.venv/bin/python -m unittest discover -s research/grab-cylinder
```

The cylinder center in the arm base frame is (42.76, 51.56, −87.93) mm. Its
radius is 17.25 mm, its length is 122.21 mm, and the twin's XYZ Euler rotation
is (63.94°, 0°, 64.86°). Its local Z axis points 26.06° above horizontal.
The cylinder stays fixed. The experiment tests enclosure and release.
Lifting, retention against a disturbance and marker tracking remain untested.

For a new target, pass `--scene path/to/scene.json` with one contact-enabled
**Cylinder** exported from the twin, or supply another `--seed`. Convert the
tracked rigid body to the cylinder center and axis in the base frame first.
Use the calibrated marker-to-cylinder transform. The scene uses mm and
extrinsic XYZ degrees. Rotation about the cylinder axis is immaterial.
The planner can reject a case. Exhausting its search budget does not establish
that the cylinder is unreachable.

## Single-plan search and actuation

[policy.py](policy.py) resolves three time-varying bend vectors into pairs of
adjacent unilateral tendon commands. It searches magnitudes and directions
with a cross-entropy method. It favors sustained side contacts spread around
the cylinder and small gaps, and penalizes end-cap approaches, large commands,
indentation and possible self-intersection. Candidate screening drops inertia
for speed. Final checks include inertia and release at 240, 480 and 960 Hz.
The seed 47 policies store selected, rounded knots for immediate replay.
The 26 s sequence has separate knots. Simply slowing the 6.5 s sequence
changes material history and loses enclosure. No policy training is needed.

The reference command passed one-at-a-time ±1 mm position and radius
changes and ±1° rotations. A ±2 mm radius change broke the hold criterion.
Replanning at 15.25 and 19.25 mm recovered the wrap and release in local
simulation. The unchanged command also depends on assumed surface friction.

The input is a feedforward schedule of ideal virtual motor positions at 60 Hz.
The study uses the twin's motor mapping, quantization, delay and force-per-step
scale, and checks travel, rate and tension limits against [pins.json](../../pins.json)
and the model ceiling. The live session also runs the twin's virtual sensors
and compares every streamed pose with the batch solve. It does not close a
loop on those observations. The motor model assumes zero backlash and omits
the PID, acceleration limits, changing transmission and slack of a real
drive. Do not send the simulation trajectory to the robot.

## Interpreting the result

A loaded side contact has a modeled normal reaction above 0.08 N, gap below
0.2 mm and at least 3 mm of margin from either cap. The contact arc unwraps
angles around the cylinder in link order. It spans the outermost loaded
points and can include gaps. The acceptance test requires all of the following.

- Throughout 2.4–3.4 s, at least three loaded links and an arc over 180°.
- Under 0.6 mm peak modeled indentation and positive center spacing after
  subtracting radii for pairs at least three links apart.
- Throughout 6.0–6.5 s, zero modeled normal reaction and over 5 mm clearance.

Multiply these times by four for the slow case. A clear arm can retain a bend.
The spacing test is a proxy. The solver does not resolve self-collisions.
The reported forces come from the contact solve, independently of tendon
tensions. No contact force has been measured.

[Newton VFP](../../numeric-rigidlink/solvers/newton_vfp.py) supplies the
same dynamics to the planner and the digital twin. The [Warp material
update](../../numeric-rigidlink/solvers/vfp_material.py) tracks plastic flow,
relaxation, tendon routing and joint friction. The [cylinder solver](../../numeric-rigidlink/solvers/cylinder_contact.py)
uses Newton's mass factor to solve projected unilateral contact with
Coulomb friction. It uses effective link weights and cylindrical inertia,
the convex envelope of the printed link rings, flat cylinder ends and one
contact per link. The numerical normal stiffness is 20 kN/m and the example
surface friction coefficient is 0.4. Both need physical calibration.
The local planner defaults to CPU. Set `SPIROB_PLANNER_DEVICE=cuda:0`
to use a compatible local GPU. On kole each GPU has its own persistent
Python process and CUDA graphs in the same planner container. Discovery, friction
checks, trajectory optimization and simulated MPC forecasts group candidates
by starting state, material and cylinder. Each branch has separate joint
positions, velocities, plastic references, friction and routing history.
Shorter motions are trimmed before scoring. The original candidate order
breaks ties. Sequential feedback updates still run in time order.

The legacy discovery and MPC searches have a separate batching policy.
One request can use both GPUs. The helper starts when a second batch is
available. For long searches the primary can run two batches of 16 while
the helper runs one alongside the viewer. For a generation of 32 candidates
the primary takes 22 and the helper takes 10. Only host arrays cross the
process boundary. If the helper stops, the primary retries its batch and
finishes the request. The next request can start a fresh helper.

Set `SPIROB_PLANNER_GPUS=1` on the laptop server to use only the primary
for simulations. The default is `2`, with automatic fallback on single-GPU
hosts. An explicit batch width disables the uneven split for short searches.
Set `SPIROB_BATCH_SIZE=1` when launching the planner to use serial evaluation
locally and on the SSH worker. The CPU path keeps the configured thread pool.
No physical command or controller timing changes with batch width.

To compare [batched and serial planning](benchmark_batch.py), run
`python research/grab-cylinder/benchmark_batch.py` on a CUDA host with
the provisioned fit. This warms the kernels, searches 96 approaches to
a fixed horizontal cylinder (20 mm radius, 180 mm long), checks friction
at ±1%, and compares ordered trajectory digests and complete plan data.
Use `--shards 6` for 16 initial approaches, or `--optimize --shards 14`
to run a reduced one-generation optimization. The benchmark measures one
run per mode, excluding container startup, SSH and compilation. It exits
with an error if the two results differ.

On kole's RTX 3060, the following single-run comparisons used the same
device for both modes within each row. Times include scoring and trace
hashing. The full discovery comparison shared GPU 0 with the viewer.
The smaller jobs ran on GPU 1. Load on the host can change these timings.

| Search | Serial | Batch of up to 16 | Speedup | Identical traces | Identical plans |
| --- | ---: | ---: | ---: | ---: | ---: |
| 96 initial approaches | 367.6 s | 93.2 s | 3.94× | 136 | 20 |
| 16 initial approaches | 40.6 s | 12.4 s | 3.29× | 28 | 6 |
| Reduced optimization | 80.6 s | 29.7 s | 2.71× | 49 | 8 |

The trace comparison covers all recorded link poses, modeled normal loads,
contact geometry and winding angles. The plan comparison includes order,
prediction fields, controls, preview frames and rejection counts. The
optimization benchmark includes the shard's ranking scores.

A separate cold SSH check used the UI's inclined R20 example and the
first of 12 shards (12 approaches). Including transfer, container startup
and compilation, serial evaluation took 44.7 s and batching took 30.4 s.
Both responses returned the same plan and the same 11 marker rejections.

### Plan this goal on a persistent worker

Run `.venv/bin/python research/grab-cylinder/benchmark_worker.py --interleave`
from the repository root. This sends the offline UI's **Plan this goal**
request to kole twice, with a different cylinder and winding in between.
The reference is the full sorted JSON response from the disposable worker
at `1da7033`, hashed without its random plan ID. For a different host, use
`--host HOST --save --reference data/grab-cylinder/before.json` before a
change and repeat without `--save` afterward. The benchmark never runs motors.

Run `.venv/bin/python research/grab-cylinder/benchmark_worker.py --compare-gpus`
for a warm comparison on the same container. It checks that the helper ran
in two-GPU mode and matches both responses to the same reference. A worker
restart during the measurements invalidates the comparison.

After adding a second dual-GPU host, run
`.venv/bin/python research/grab-cylinder/benchmark_worker.py --host kole --compare-hosts SECOND_HOST`
with its SSH alias. This warms the pool and times the same goal on kole and
on both machines. It verifies the ordered plans, commands, preview frames,
friction checks and rejection counts, excluding the plan UUID and machine
attribution. A failed route group invalidates the timing. Different GPUs or
driver versions can produce numerical differences. The check is exact.

On kole's RTX 3060 (GPU 1), the inclined R20 fixture used 144 initial
routes, the deployed VFP fit, full speed and a clockwise 90° goal at the
cylinder center. Wall time covers planner dispatch, SSH, simulation,
ranking and the returned previews. The separate **Test** call is excluded.
The disposable worker took 77.0 s. Immediately after starting the persistent
worker, the first goal took 75.3 s including remaining compilation. The
repeat after switching scenes took 56.5 s. A separate request through the
restarted laptop server's `/simulation/plan` HTTP endpoint took 58.5 s on
the same worker. All eight returned plans were partial grasps. Their order,
commands, predictions, preview frames and all rejection counts matched the
reference exactly. These are individual observations on a shared machine.

With both RTX 3060s visible in one container and the viewer running on
GPU 0, warm measurements on kole were as follows.

| Simulation | GPU 1 only | Both GPUs | Time saved |
| --- | ---: | ---: | ---: |
| Plan this goal, same 144 routes | 57.0 s | 42.6 s | 25% |
| Optimize, selected high approach, 4 generations of 32 | 68.0 s | 56.0 s | 18% |

The eight plans still matched the reference. The separate overhand trial
matched the saved commands, frames and 190.4° predicted wrap. An equal
16/16 split took 66.9 s for that trial. The 22/10 split accounts for the
viewer load on this machine. These timings are single runs and exclude
compilation. Final ranking and sequential control steps still run in order.

### Material fits and traces

The live case uses the December 20 final-transfer fit provisioned on Kole.
Two optional sensitivity checks require separate private files locally.

- `--fit transmission` uses the locked transmission-v1 update.
- `--fit profile` uses the December 21 L2 profile with lowest training loss
  in the yield sweep. The fit covers small motions. A large curl extrapolates
  well outside that evidence. It stays curled after unloading, so the
  reference sequence adds an opposing tendon pulse to open the arm.

Each result contains the scene, selected vectors and acceptance metrics,
plus the 240 Hz trace of endpoint positions in metres, XYZW orientations,
contact locations, normals, gaps, model reactions, tendon tensions and
the 60 Hz virtual motor commands. Tests at three timesteps check numerical
sensitivity. The same profile and reset state underlie all three.
