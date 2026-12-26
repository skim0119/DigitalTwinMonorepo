# SpiRob digital twin

![Simulation](https://img.shields.io/badge/Simulation-BE185D?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Docker](https://img.shields.io/badge/Docker-475569?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![Web UI](https://img.shields.io/badge/Web_UI-475569?style=flat-square)

**Arm models** come from [`numeric-rigidlink`](../numeric-rigidlink/README.md).<br>
**Experiments and controls** use [`experiment-runner`](../experiment-runner/README.md), [`debug-board`](../debug-board/README.md), and the PID implementation in [`control_core`](../control_core/README.md).<br>
**Recordings** can be reviewed with [`motion-board`](../motion-board/README.md).

The twin uses shared rig settings from [pins.json](../pins.json).

The model, motor response and synthetic measurements are a working simulation.
The included motor scales, marker locations, noise and delays are initial
estimates. They need calibration against recordings before the twin can be
expected to match the physical arm. A simulation cannot produce the same
individual noisy measurements as an independent physical trial.

## Switch arm models

In the force viewer, choose an **Arm model** and click **Switch & reset**.
This stops active simulated controls and cancels the current trial and
queued repeats. The twin waits for recordings to close, resets the arm
and keeps the applied scene. A running simulation resumes automatically.
A paused simulation stays paused. Download any replay you want to keep
before switching. Finish any scene edit first.

The right column shows the saved fit date for each loaded
configuration. **No fit** means no Newton fit is recorded. **Undated fit**
means the fit predates date tracking or lacks a valid date. **Refit needed**
marks parameters inherited from an older model. The viewer reads these
labels at startup. A fit date does not certify physical accuracy.

The selection lasts until the twin restarts. The fast linear model uses
four substeps in free space and ten with colliders. The other Newton presets use
64 and may run slower than real time. All six use the tiled Newton solver
with or without colliders on compatible CUDA GPUs (compute capability 8.0
or newer with at least 99 KiB shared memory per block). CPU and smaller
GPUs use the ordinary solver.
Arm v2 combines Maxwell relaxation and angular plasticity. Its configuration
marks the parameters as initial values that require refitting.
Routed cable simulation still requires a startup configuration.

**VFP · Newton contact (experimental)** uses the December 20 fit with
Warp material history and Newton Featherstone integration. Enable contact
on a scene object to interact with the tapered links. The model filters
arm-to-arm collisions and models adjacent folds through the material law.
It starts straight. A single fixed cylinder uses the same 240 Hz implicit
contact solver as the [grasp planner](../research/grab-cylinder/README.md).
Mixed scenes and other collider types use Newton penalty contact with
at least 32 substeps per 60 Hz frame. The cylinder results below apply
only to the single-cylinder solver.

From the repo root, run
`python research/grab-cylinder/benchmark_newton.py --device cuda:0`
(or `--device cpu`) with the private fit and the frozen C++ traces in
`data/grab-cylinder/reference-17a748e.npz` (override with `--reference`).
The [comparison](../research/grab-cylinder/benchmark_newton.py) replays
two tendon sequences in free space, with an inclined R10 cylinder and
with a horizontal R20 cylinder. The archive holds the exact 240 Hz commands
and C++ poses, gaps and loads at 60 Hz. Exit status 1 flags a discrepancy above
5 mm link RMS, 10 mm tip p95, three frames at contact onset or last
contact, or 0.6 mm peak overlap. Missing contact or failure to release
also fails the comparison. These are engineering checks against a model,
not physical validation or a contact force measurement.

On kole (RTX 3060), all six comparisons passed. Horizontal R20 tip
p95 was 0.12 and 1.86 mm. Peak overlap was 0.31 and 0.16 mm.

**VFP · free space only** runs the December 20 final-transfer fit from
[plasticity estimation](../research/plasticity-estimation/README.md) on CPU.
It interpolates loads at a maximum step of 1/240 s. Scene objects remain
visible but exert no force. The twin resets straight, while recorded trial
validation starts from the measured joint rotations.

To enable both options, concatenate the flattened VFPm and VFPp arrays from
`data/plasticity-estimation/final-transfer/coefficients.npz` in that order
as little-endian float64 in `data/digital-twin/models/vfp.bin`. Keep this
file private. Restart the viewer after provisioning. The preset verifies
the checksum. Both presets use the shared Warp material kernels.
With the private trial and study sources present, run
`PYTHONPATH=numeric-rigidlink python digital-twin/tests/benchmark_vfp.py`
from the repository root to compare with the original solver. This separate
float64 parity check has a tighter orientation tolerance than the grasp
comparison. The float32 preset currently misses that orientation tolerance
(maximum difference 0.0011 degrees).

## Start

Install and start Docker with Compose v2. The host also needs Git and
Python 3.9 or newer for configuration and `make` for the launcher. Run from
the repository root.

```sh
make create-digital-twin
```

- [Viser arm viewer](http://127.0.0.1:8080/) shows the arm, measured marker
  locations, tendon forces, motor steps, sensor readings and simulation speed
  relative to real time. Under **Marker poses**, compare all markers on
  seven plots covering XYZ position (mm) and XYZW quaternion in the capture
  frame. Each marker keeps its color across the five-second plots.
- [Control board](http://127.0.0.1:8010/) supports experiments, PID Multi,
  Continuous interaction, Visual winding and Homing. PID Multi, Continuous
  interaction and Visual winding have no motor travel or cumulative tightening
  step limit by default. Each winding command still stops at its target.
  Homing and experiment playback retain their step limits. The Xbox controller
  tool is unavailable in the twin.
- Run the same [GPIO monitor](../stream-gpio-monitor/README.md) you use for
  the Pi on your own computer. In its header, enter the workstation’s reachable
  hostname or IP and port `5050`, then select **Connect**. For a local twin,
  select **Local** and **Connect**. Port `5050` serves telemetry only.
  `GET /api/status` returns JSON and `GET /api/stream` streams the same state
  as server-sent events every 100 ms.
- [Motion Board](../motion-board/README.md) reviews saved recordings separately.
- The experiment server listens at `http://127.0.0.1:8000`.

These are the default ports and they bind to local loopback. On a workstation,
forward them through SSH to use the viewer from another computer. To stop the
container, run `make stop-digital-twin`. Inspect messages with
`make digital-twin-logs`.

## Replay a session without the GUI

Reset the idle arm to start a fresh trace. Run the experiment or operate
the controls, then select **Download batch replay**. Resetting or applying
a scene clears the trace. Download before 500,000 physics frames. The
standalone viewer (`python digital-twin/standalone.py`) has the same button.
Save replays under `data/` and run from the repository root.

```sh
python numeric-rigidlink/twin_batch.py data/spirob-replay*.json \
    --device cpu --final-only --output data/numerical/rigidlink/tips
```

Choose a new output directory each time. Omit `--final-only` for per-frame
poses, forces, contacts and available sensor readings. The replay drives
the recorded motor positions or tendon inputs through the same model.
It does not rerun the live controller. The batch clock can change the
timing and noise of virtual measurements. See the
[headless batch guide](../numeric-rigidlink/README.md#headless-twin-batches)
for motor and tendon CSVs, saved scenes and Python optimization.

## View the live arm in VR

Rebuild with `make create-digital-twin`. Open the viewer in a headset browser
that supports [immersive WebXR](https://developer.mozilla.org/en-US/docs/Web/API/XRSystem/isSessionSupported).
Select **Immerse** and allow VR access. The arm appears at real scale about
65 cm ahead. Move your head to inspect it. Use the headset’s system menu to
exit. The plots and controls stay in the browser and can be used from a
second computer during VR.

### Kole over HTTPS

Open [Kole’s VR viewer](https://kole.mechse.illinois.edu:8443/) from a network
that can reach Kole. On each permitted headset, first transfer **SpiRob-CA.crt**
from the issuing Mac over a trusted connection and install it as a trusted CA
for the browser. The file is in `~/.config/spirob-twin/kole/` on that Mac.
Verify its SHA-256 fingerprint before trusting it:

```text
DA:AE:BF:5A:26:7C:3D:79:45:03:EE:8F:7C:7D:B9:8A:9A:DA:A9:16:91:F9:10:CA:C9:B5:12:0E:86:1E:FF:15
```

Reload the page and check that it opens without a certificate warning. Plain
HTTP on the LAN cannot enable **Immerse**. If the headset browser ignores
user-installed CAs, use a certificate it already trusts.

**Host setup.** On Kole, `make create-digital-twin` starts Nginx automatically
when `~/.config/spirob-twin/tls/` contains `viewer.pem` and `viewer.key`.
It uses the twin’s bind address and port 8443, forwarding HTTPS and secure
WebSockets only to the viewer. Existing HTTP and control ports remain unchanged.
Restrict access to trusted users. TLS does not authenticate users, and the
viewer can pause or reset the shared simulation. `make stop-digital-twin`
stops both containers and retains the certificates.

**Renewal.** Before 20 March 2029, run the following on the issuing Mac
with [mkcert](https://github.com/FiloSottile/mkcert). Keep the CA private key
on that Mac. Reusing the same CA preserves headset trust.

```sh
export CAROOT="$HOME/.config/spirob-twin/ca"
cd "$HOME/.config/spirob-twin/kole"
test -f "$CAROOT/rootCA-key.pem" &&
  mkcert -cert-file viewer.pem -key-file viewer.key kole.mechse.illinois.edu &&
  scp viewer.pem viewer.key kole:.config/spirob-twin/tls/ &&
  ssh kole 'cd ~/github/DigitalTwinMonorepo && python3 digital-twin/manage.py https'
```

The last command starts or replaces only Nginx while the twin is running.

## Place objects around the arm

Open **Environment → Edit scene and pause** in the [Viser viewer](http://127.0.0.1:8080/).
This editor runs in the full digital twin with either the force or routed model.
It is shared by all connected viewers. Finish active controls and experiments
before editing.

1. Choose a box, sphere, cylinder, capsule or **Post** and click **Add shape**.
   Post places the existing routed example's 30 mm diameter cylinder beside the tip.
   To use local CAD, click **Import STL or OBJ** in the browser connected to the
   twin. The browser sends the file to that host, including when connected over SSH.
2. Pick an object from the list. Drag the arrows and rotation arcs, or edit
   XYZ position in mm and rotation in degrees. The arm hangs along negative Z
   from the origin. Cylinders and capsules use local Z. Capsule height excludes
   both end caps. A thin box works as a finite wall or floor.
3. **Visible** controls the drawing. **Contact** independently makes a fixed
   Newton collider. Orange objects have contact enabled. Teal objects are
   visual references. Meshes start as references, centered on their bounds.
   Set **mm per mesh unit** to 1 for mm or 1000 for metres. For contact, choose
   a bounding box or a convex hull. Both fill openings and concavities.
4. Use **Contact visualization** to inspect the collision geometry in green.
   Avoid starting with the arm inside a collider. **Apply and reset arm** installs
   the preview and resets the simulated motors and arm. Uncheck **Pause simulation**
   to run. Resuming or starting control before applying discards the preview.
   Contact points and fixed-length normals show touching arm/object pairs
   in the applied scene. They do not measure force. Check timestep convergence
   before interpreting contact motion quantitatively.

The [default twin model](../numeric-rigidlink/configs/digital-twin.json)
uses four physics substeps per frame in free space and at least ten when
the scene includes a collider. Its `solver.contact` settings control normal
stiffness (N/m), normal damping and tangential friction gain (N·s/m).
The surface friction coefficient remains per object. These are numerical
settings for interactive use. Expect slight indentation under load.

**Save scene JSON** downloads the current scene (including any preview) with
embedded mesh files. Use **Load scene JSON** while editing to replace the
preview, then apply. Save before restarting the container. A new container
starts with an empty editor. Each new experiment's `twin.json` includes the
applied scene and its mesh data. Only upload assets you intend to share with
the twin host and its users. Import reads geometry only. Limits are 8 MiB
and 100,000 triangles per mesh, 32 objects and 24 MiB per encoded scene.

### Keep the scene controls open in a terminal

Run this from the repository root on your computer. Use an SSH host with
key-based Docker access, or substitute `local` for local Docker. The terminal
panel uses Python 3.9+ with curses and needs no extra network port.

```sh
python3 digital-twin/scene_tui.py kole
```

Wait for **CONNECTED**, then press **Space** on the box. Press **↓** and
**Space** to add the sphere. The panel sends toggles automatically, grouping
quick taps into one simulated arm reset. **Local** shows the desired state
and **Live** shows which objects the twin has confirmed. An asterisk marks
a pending change.

| Keys | Action |
| --- | --- |
| ↑ / ↓ | Select a box, sphere, cylinder, capsule or post |
| Space | Toggle the selected object on the live twin using its saved settings |
| v / c | Edit visibility or contact independently, then press Enter |
| ← / → | Select X, Y, Z (mm), RX, RY, RZ (degrees) or uniform scale |
| + / − | Increase or decrease the selected value |
| [ / ] | Change the adjustment step |
| e | Type a value, then Enter to accept or Esc to cancel |
| r | Restore the selected object's preset transform |
| Enter | Apply all marked changes with one simulated arm reset |
| q | Quit and leave the running scene in place |

The panel saves edits locally as you make them in the Git-ignored
`data/digital-twin/scene-tui/` directory, separately for each host and preset
file. Reopening restores those settings. Enter applies pending edits to the idle twin.
After a restart, if **Local** is on and **Live** is off, Space restores that
object. Enter restores all marked objects. If the twin is busy or offline,
apply pending changes with Enter once it is available.
The panel reconnects automatically and never submits edits on connection.
Finish GUI edits and control sessions before applying. An object switched
off stays in the preset list and leaves the simulation entirely.

The [default presets](scene-presets.json) use the same format as the Viser
scene download. To use your own objects, including embedded meshes, run
`python3 digital-twin/scene_tui.py kole --presets /path/to/scene.json`.
Use distinct names for objects you want to control separately.

### Script individual changes

Single commands are also available for scripts, for example
`python3 digital-twin/scene_tui.py kole box --size 30 60 60 --at 35 0 -180`.
Use `list` to inspect the scene and `remove box` to remove the named object.
Dimensions and XYZ positions use mm. Use `--rotate RX RY RZ` in degrees.
Primitives default to contact on. Add `--no-contact` for a visual reference.
`mesh part.obj` or `mesh part.stl` defaults to visual only. Add `--contact`
for a box collider or `--contact --hull` for a convex hull.
Each command replaces the object with the same name (defaulting to the shape
type). Use `--name` to place multiple boxes. `load scene.json` replaces the
whole scene. Changes reset the idle simulated arm and preserve its pause
state. Finish GUI edits and active control sessions before making changes.

## Run an experiment

Open the [control board](http://127.0.0.1:8010/), select **Experiments**, and
upload a force table. The board checks the table and shows its duration before
running it. Enable marker positions if the result should include the synthetic
point cloud, then start the experiment. The latest ten uploads appear with
status and a download button when each result is ready.

You can also use the same force table and HTTP request as the Pi, changing the host.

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

Runs are stored under [data/digital-twin/runs](../data/digital-twin/runs/),
which is Git-ignored. Each folder contains the usual actuation, controls,
poses, run metadata, diagnostics and result files. `twin.json` records the
resolved model, twin settings, rig settings, device and repository revision.
By default, new HTTP uploads are automatically removed once they fall outside
the latest ten finished HTTP runs. Older recordings that existed before this retention
policy are preserved. To review recordings, start motion board with its
`--output-dir` pointing to this directory.

Debug-board sessions and experiments share one motor lock.
Visual winding uses the existing manual controller and step sizes with
simulated motors. Homing runs the same Pi homing algorithm using simulated
load-cell and mocap samples. It reports whether the simulated arm actually
met the homing criteria. Homing CSV logs and result metadata are saved in the
`debug/` subdirectory of the configured recordings directory. The algorithm's
measured posture gains and the twin's response have not been calibrated
against each other, so convergence depends on the selected model.
The viewer shows the arm and its diagnostics. Use the control board for tendon
forces and motor winding; the viewer retains pause and reset for simulation
diagnostics. Experiments and their downloads are also on the control board.
With six tendons, the PID controls share the simulated motor and sensor
response with the experiment server.
Models with another tendon count can be viewed but cannot use the six-motor
experiment and debug-board interfaces.

## Configure the twin

The central configuration is [settings.json](settings.json). It selects the
arm model and device and contains all virtual motor, sensor and mocap settings.
To make changes that stay local across rebuilds and Git updates, copy it once
and edit the copy.

```sh
cp digital-twin/settings.json digital-twin/settings.local.json
# Edit digital-twin/settings.local.json, then apply it
make create-digital-twin
```

The local file is Git-ignored. When it exists, `make create-digital-twin`
loads it automatically. Otherwise the command uses the tracked `settings.json`.
To select another profile for a run, use
`make create-digital-twin TWIN_SETTINGS=path/to/settings.json`. Older profiles
without a `runtime` section inherit that section from the tracked defaults.
The command rebuilds as needed and recreates the container, so edits take
effect on every run. Recreating interrupts an active simulated experiment.
Recordings and the Docker kernel cache are preserved.

| Section | What to edit |
| --- | --- |
| `runtime.model_config` | Path relative to `numeric-rigidlink/`, such as `configs/digital-twin-routed.json` |
| `runtime.device` | `cpu` or a CUDA device such as `cuda:0`. CUDA uses the Docker GPU configuration and requires an NVIDIA host with Docker GPU support and Compose 2.30 or newer. |
| `runtime.bind_host`, `runtime.ports` | Host IP address and ports for the experiment server, debug board, monitor and viewer. The command prints the resulting addresses. |
| `runtime.recordings_dir` | Git-ignored output directory under the repository's `data/` directory |
| `runtime.experiment_keep_runs` | Number of recent finished HTTP runs to retain (default 10; 0 keeps all new runs) |
| `seed` | Random seed for the simulated measurements |
| `motor` | Command delay, steps per mm, force per step for force models, and backlash |
| `load_cell` | Sample rate, delay, noise and per-motor bias |
| `mocap` | Sample rate, delay, jitter, noise, dropout, capture-frame transform and marker link indices |

Setting `runtime.bind_host` to `0.0.0.0` makes the services reachable from
the network. The debug board and experiment server accept control commands
from clients that can reach them.

For a temporary override, the existing `TWIN_CONFIG` and `TWIN_DEVICE` Make
variables take precedence over the selected profile. For example,
`make create-digital-twin TWIN_CONFIG=configs/maxwell.json TWIN_DEVICE=cuda:0`.
The resolved profile is copied to the Git-ignored `data/digital-twin/.generated/`
directory and included in each recording's `twin.json`. Edit the source profile,
not the generated copy.

The default is [digital-twin.json](../numeric-rigidlink/configs/digital-twin.json),
a four-substep force model chosen for CPU responsiveness. The routed configuration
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
Shared rig limits and PID defaults remain in [pins.json](../pins.json). The
twin uses the runner's motor mapping in
[config.ini](../experiment-runner/experiment_runner/config.ini) for both
experiment playback and control-board interaction. Calibrate
the twin profile against measured step, load and mocap recordings.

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
