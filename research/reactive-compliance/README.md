# Reactive compliance

**Start here.** [Paper PDF](../../manuscript/reactive-compliance/paper.pdf) · [Supplement](../../manuscript/reactive-compliance/supplement.pdf) · [Manuscript](../../manuscript/reactive-compliance/README.md) · [Numerics](../../numeric-rigidlink/research/reactive-compliance/README.md) · [Loihi](deployment_loihi/README.md) · [Data guide](../../data/reactive-compliance/README.md) · [Recording index](../../data/reactive-compliance/manifest.csv)

**Question.** Can a small spiking circuit use tendon tension to help a soft arm yield at an unexpected obstacle while continuing its task? The current paper, *How Much Feedback Does a Tendon-Driven Soft Arm Need to Yield?*, is primarily numerical. For a quick visual introduction, watch the [single-obstacle comparison](../../data/reactive-compliance/media/demo.mp4) and [random obstacle fields](../../data/reactive-compliance/media/random.mp4).

**What the results support.** In the randomized simulation the shared E–I controller reduced positive mechanical work and peak force. Throughput varied with placement and force limit. A simple filtered controller remains an important comparator. A hardware load gauge measures tendon tension. It cannot establish obstacle force or electrical energy consumption. See the [research log](../../manuscript/reactive-compliance/progress_report.md) for changes between studies.

## Follow the signal

1. The [spiking ring and motor populations](controllers/spiking_motion.py) advance the target. The [tip tracker](experiment/single_tip.py) and [filter](experiment/tip_filter.py) provide motion capture feedback. A single free marker supplies position only. Preserve every available arm_* pose.
2. The [motion controller](experiment/progress_circle.py) and motor populations convert position error into six tendon commands. In matched comparisons keep motion feedback active in both conditions. **Reactive feedback OFF** disables the tension-based correction. **Reactive feedback ON** allows it.
3. The [physical reflex](controllers/timed_reflex.py) processes unexpected changes in tendon tension. The [integrated controller](controllers/adaptive_laps.py) gates brief reductions. [Phase memory](controllers/phase_memory.py) is a separate learning mechanism for subsequent passes.
4. The [asynchronous receiver](controllers/async_physical.py) applies fresh chip responses and decays old corrections. On the physical asynchronous path the CPG and motor circuit run locally. Replay processes recorded data. In teacher mode the immediate reflex is local and Loihi contributes to later learning. Only a fresh live chip response applied to the arm counts as direct Loihi feedback.

## Study map

| ID | Question and entry point | Evidence |
|---|---|---|
| RC01 | [Passive arm and obstacle model](../../numeric-rigidlink/research/reactive-compliance/arm.cpp) | [Circle rollouts](../../data/reactive-compliance/simulation/results/) |
| RC02 | [Simple filters versus neural feedback](../../numeric-rigidlink/research/reactive-compliance/primary.py) | [Matched comparison](../../data/reactive-compliance/simulation/results/motor_test.csv) |
| RC03 | [Shared, local and six-cell controllers](deployment_loihi/LOCAL.md) | [Ablations](../../data/reactive-compliance/simulation/results/motor_ablation.csv) and [local results](deployment_loihi/local_results.csv) |
| RC04 | [Spiking CPG](../../numeric-rigidlink/research/reactive-compliance/spiking.py) | [Cycle raster](../../manuscript/reactive-compliance/figures/cycle.pdf) |
| RC05 | [Noncircular paths](deployment_loihi/PATHS.md) and [six spheres](deployment_loihi/FIELD.md) | [Path results](deployment_loihi/path_results.csv) |
| RC06 | [Surrogate optimization](deployment_loihi/SURROGATE.md) | [Train](deployment_loihi/sg_training.csv) and [test](deployment_loihi/sg_results.csv) |
| RC07 | [Work and speed](deployment_loihi/WORK_SPEED.md) | [Per-trial results](deployment_loihi/work_trials.csv) |
| RC08 | [Randomized fields and grazing encounters](deployment_loihi/RANDOM_FIELDS.md) | [Layouts](deployment_loihi/random_layouts.csv) and [summary](deployment_loihi/random_summary.csv) |
| RC09 | [Chip quantization](deployment_loihi/QUANT.md) | [Standard](deployment_loihi/quant_standard.json) and [challenge](deployment_loihi/quant_challenge.json) |
| RC10 | [Physical tracking and paced feedback](experiment/paced.py) | [Physical attempts](../../data/reactive-compliance/experiments/RC10/) and [session analyses](sessions/) |
| RC11 | [Integrated spiking motion and learning](deployment_loihi/PHYSICAL_LAPS.md) | [Integrated attempts](../../data/reactive-compliance/experiments/RC11/) and [teacher sessions](experiment/teacher_sessions/) |
| RC12 | [Delay simulation](deployment_loihi/ASYNC.md) and [physical adapter](experiment/async_physical.py) | [Delay benchmark](deployment_loihi/build/async/summary.csv) and [physical session report](experiment/async_session/RUN.md) |

**RC12 is incomplete on hardware.** The two archived clear approaches ended before active feedback. The idle sequence revision in the session folder has only offline mock coverage. Do not treat the delay simulation as a successful arm run or run historical session launchers unchanged. Their paths, revision pins and lab endpoints refer to the original setup.

## Reproduce offline

Run from `research/reactive-compliance/`. The default `make` lists targets. No target in this directory opens a hardware connection. The commands below are a reproducibility procedure, unexecuted during this migration.

1. Restore private `data/reactive-compliance/`, relevant `data/archives/` sessions and `manuscript/reactive-compliance/` at repository root. Preserve relative links. Source alone does not contain the paper, historical calibration or chip evidence.
2. Use the repository's Python 3.11 environment or create a separate environment using [requirements-offline.txt](requirements-offline.txt). Set `PYTHON` to an absolute interpreter path if overriding the default. Use a C99 and C++17 toolchain. For paper outputs install Times New Roman, latexmk, LaTeX, Poppler, zip and unzip. Movies need ffmpeg. Keep the older Nengo environment described in [Loihi setup](deployment_loihi/README.md) separate.
3. Restore links and build from source. Force compilation on a new machine to avoid reusing archived native libraries.

```sh
make links
make -B -C ../../numeric-rigidlink/research/reactive-compliance libraries
make verify
make paper
```

| Additional command | Scope |
|---|---|
| `make catalog` | Reindex local archive paths and hashes. Only use with the full local archive mounted. Manual [annotations](../../data/reactive-compliance/annotations.csv) are separate. |
| `make controllers` | Run local Python controller tests. |
| `make async` | Recompute the delay study from the private direct latency trace. |
| `make fields` | Regenerate random and grazing rollouts and confirmations. Replaces working tables. |
| `make reproduce` | Regenerate sensory and circle studies, checks, paper package and animations. Uses existing field and chip evidence. |

These targets are separate so a manuscript edit does not require fresh chip measurements. For full numerical regeneration follow RC05–RC08 in order and run `make reproduce` afterward. Historical instructions may assume a specific workstation. Run deployment scripts from [deployment_loihi](deployment_loihi/), and numerical scripts from the [numerical study](../../numeric-rigidlink/research/reactive-compliance/). The controller, figure, analysis and animation subfolders expose source links for navigation. Run the Makefile targets from here to preserve working directories.

## Trace a recording or figure

Open [manifest.csv](../../data/reactive-compliance/manifest.csv). Filter by study, shape, period and feedback label. Group identical SHA-256 values before counting attempts. Inspect the protocol and actual neural replies before assigning a backend. The catalog covers archived marker-pilot and Loihi teacher arm logs, including recovery and interrupted attempts. It is not an index of every generated media file or every board packet. Record manually confirmed obstacle location, controller revision, inclusion decision and figure ID in [annotations.csv](../../data/reactive-compliance/annotations.csv).

For integrated logs, [lap_metrics.py](analysis/lap_metrics.py) audits the expected adaptive schema. Earlier paced logs and asynchronous transport require their own analysis. Never pool periods, controller generations, obstacle placements or stages of learning. Use the [data guide](../../data/reactive-compliance/README.md) to find original and derived records.

| Paper material | Generator | Working inputs |
|---|---|---|
| Encounter, maps, response, shapes and raster | [figures.py](paper_figures/figures.py) | [Circle tables](../../data/reactive-compliance/simulation/results/) and numerical reruns |
| Sensory activity | [sensory_report.py](paper_figures/sensory_report.py) | sensory_* tables and neural traces |
| Field comparison and supplement rows | [field_evidence.py](paper_figures/field_evidence.py) | random and grazing rollouts, quantization reports and simulator |
| Delay results outside the paper | [plot_async.py](paper_figures/plot_async.py) | [Delay study](deployment_loihi/build/async/) |

[Publication figures](../../manuscript/reactive-compliance/figures/) belong to the manuscript. [Frozen evidence](../../data/reactive-compliance/manuscript/frozen/) preserves the pre-migration version. Compare regenerated outputs against that copy before replacing a result.

## Lab boundary

[Experiment scripts](experiment/) own copies of the tracking, motor and feedback modules. [Support](support/) contains homing and probe dependencies. Hardware uses the repository [control core](../../control_core/README.md), root [pins.json](../../pins.json), and [stream-mocap](../../stream-mocap/README.md). The frozen gain is specific to the archived rig. Legacy Case 12 calibration development remains with the shared circle project and is outside this reproduction workflow. Never copy lab tokens into datasets or Git. For new sessions use the [repository procedure](../../AGENTS.md) and retain all failed and recovery recordings. The top-level deployment_loihi path is a compatibility link.
