# Rigid-link SpiRob

![Numerical](https://img.shields.io/badge/Numerical-BE185D?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Simulation](https://img.shields.io/badge/Simulation-475569?style=flat-square)

The [digital twin](../digital-twin/README.md) hosts the interactive viewer for these models.
The [debug board](../debug-board/README.md) supplies interactive controls.
The [MPC API](api/README.md) uses the same force model for live steps and
candidate rollouts. [Numeric Elastica](../numeric-elastica/README.md) is
the related continuum rod model.

## Run from this directory

```sh
python -m pip install -r requirements.txt
python run.py --config configs/default.json --duration 2
python run.py --config configs/maxwell.json --video
python run.py --config configs/routed.json --fixture post --duration 1
python -m unittest discover -s tests
```

Use `--device cpu` or select a CUDA device with `--device cuda:0`.
For the browser controls install `viser>=1.1,<2` and run
`python ../digital-twin/standalone.py`. The old `python run.py --interactive`
command forwards to that launcher. Viser uses port 8080. The debug panel uses
port 8010 and can be disabled with `--no-debug-board`.

Pass `--input commands.csv` with columns `time_s,tendon_1,...,tendon_6`.
Force commands are in N. Routed cable pulls are in mm. See the
[CSV contracts](docs/csv-schema.md) for recording formats. Outputs go to
`../data/numerical/rigidlink/` by default. Choose a distinct `--output`
directory for each replay to preserve earlier results. Use `--no-states`
to skip the joint and branch CSVs and compressed state history.
Video rendering needs FFmpeg. Use `--usd` for a Newton scene recording.

## Headless twin batches

The numerical layer owns dynamics, command interpolation, motor delay,
backlash, synthetic load cells and mocap, and contact queries. Keep GUI,
network, hardware integration and real-time scheduling in
[digital-twin](../digital-twin/README.md). When adding a control that changes
the simulation, make its input replayable here and test the round trip.

Use **Download batch replay** in either viewer or supply CSVs directly.
Run from this directory with a new output path for each batch.

```sh
out=../data/numerical/rigidlink
python twin_batch.py replay-*.json --device cpu --output "$out/replays"
python twin_batch.py --tendons --config configs/digital-twin.json \
    --scene scene.json trial-*.csv --final-only --output "$out/tips"
python twin_batch.py --settings ../digital-twin/settings.json \
    --scene scene.json motors-*.csv --output "$out/motors"
```

- Replay JSON includes the resolved model, scene and one input per physics
  frame. Run with the same geometry files and solver versions. Motor replay
  uses recorded command times for delay and backlash. Standalone replay
  uses the applied commands after slider ramps or CSV interpolation.
- `--tendons` accepts the same CSV as `run.py --input`. Motor CSVs use
  `time_s,motor_0,motor_1,motor_2,motor_3,motor_4,motor_5` with absolute
  step positions starting at time zero. The motor order comes from the
  [experiment runner](../experiment-runner/README.md). Supply the effective
  settings profile or override the CSV model with `--config`.
- Each case runs sequentially in one process without waiting for wall time.
  Each JSONL file gives simulation time, tip and link poses, tendon tension,
  shortening, contact points and normals. Motor cases also report steps,
  loads and marker poses. Synthetic sensors sample on simulation time, so
  noisy readings can differ from a live session. No PID or board service
  runs during replay.
- For optimization, `--final-only` skips intermediate observations and
  returns the final tip in meters. In Python, import `rollout` from
  [twin_batch.py](twin_batch.py) and call
  `next(rollout(case, final_only=True))["tip_m"]` on a decoded replay.
  For regular single-run CSV output, `run.py` also accepts `--scene`
  and `--no-plots --no-states`.

## Physics

[simulation.py](simulation.py) constructs the measured tapered arm.
Force commands drive angular D6 joints through Newton Featherstone with
[implicit spring and damping terms](solvers/implicit.py). The solver retains
inertia and gravity. Joint damping and velocity annealing are separate settings.
The [Warp joint law](spirob/materials/warp_joint.py) updates memory and
tendon moments on every substep. Linear, Maxwell and fractional configurations
are in [configs](configs/). See [newton-plastic.json](configs/newton-plastic.json)
for angular plasticity. Routed cable contact uses Newton XPBD in a single
scene and supports nonplastic materials.

## Fit and evaluate

[Case 13](docs/case13.md) and the arm-v2 configuration are starting points
that require a new fit. Use a fresh output directory. For example, with
the local retune recordings available, run the following from this directory.

```sh
data=../data/calibration/arm_v2_after_hx711fix_retune_20261213/mean
out=../data/numerical/rigidlink/retune
python fit.py --config configs/case13.json --input "$data" --output "$out" \
    --device cuda:0 --population 16 --generations 100
python evaluate_retune.py "$data/validation" "$out/best-config.json" \
    --settings "$out/settings.json"
```

`bash retune_gpu.sh` runs both commands with a timestamped output directory
and accepts fitter options. Repeat `--input` for additional recordings.
Use `--duration`, `--population 4` and `--generations 1` for a short smoke
test. Validate substep convergence before reducing `--substeps` for a fit.

CMA-ES proposes candidates on the host. Each [batch](fitting/batch.py)
replicates one Newton world per candidate and independent run. Warp
interpolates forces, advances material history and accumulates marker errors.
On CUDA, captured groups of eight substeps reduce launch overhead. The host
collects per-marker loss totals after each generation. Repeat `--device`
for multiple GPUs and choose a population divisible by the number of devices.
Memory grows with population, recording count and fractional history length.

The fitter saves settings, an initial configuration, generation history and
the best configuration. The evaluator reports weighted RMS position in mm
and orientation in degrees per marker. Keep held-out data separate from
training. Local research and binary state files stay outside Git.
