# SpiRob experiments

![Utility](https://img.shields.io/badge/Utility-9A3412?style=flat-square) ![Work in progress](https://img.shields.io/badge/Work_in_progress-64748B?style=flat-square) ![Python](https://img.shields.io/badge/Python-475569?style=flat-square) ![Raspberry Pi](https://img.shields.io/badge/Raspberry_Pi-475569?style=flat-square)

Use [Whole-body kinematics](../research/whole-body-kinematic/README.md) for
new recordings. Its **Presets** menu replaces the Exp 1–3 and retune
collectors. Select **Staircase** with one motor for Exp 1 or add a partner
for Exp 2. **Long creep** is Exp 3. The old command sheet used M1 twice
at 1 kgf and twice at 2.5 kgf, with a reset between runs.

[Calibration phase definitions](calibration.py) are shared with the retune
analysis tools here. [Motion Board](../motion-board/README.md) displays
historical [experiment-runner](../experiment-runner/README.md) recordings.

## Model-fitting CSVs from historical Exp 1 recordings

From the checkout that holds the raw recordings:

```sh
.venv/bin/python -m experiment.postprocess_hysteresis
```

The exporter reads local single-tendon Exp 1 bundles and writes one CSV per
complete cycle under `output_postprocessed/tendon_N/<trial>/<run_id>/`.
It keeps earlier complete cycles from interrupted trials, with the original
run status in every file and in `manifest.csv`. Cycles with a gap greater
than 0.25 s in the aligned data are excluded. A force sample must precede
the pose by at most 0.10 s.

Poses are relative to the matching `arm_base` pose in the same mocap frame.
Each row retains trial elapsed time, measured force, and the original cycle
number. The pose origin is shared across cycles so residual bending and
shakedown remain visible. Fit consecutive cycles with their loading history
when estimating a memory-dependent model.
