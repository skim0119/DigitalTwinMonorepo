# Plastic rest bend and yield experiments

These scripts run the overdamped arm model in simulation. No hardware interfaces or motor commands are used. Run from this directory. Store generated data outside the source tree. Use an empty output directory per fitted profile.

## Reproduce

Use a Python environment with the numerical project's dependencies and a GPU-enabled JAX. The reference run used JAX 0.10.2 with NumPy 2.5.5 on two RTX 3060s. The reduction scripts require only NumPy. They were also tested on NumPy 2.4.6. Activate the environment first.

```sh
set -eu
out=$(mktemp -d)
echo "$out"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v test_study
CUDA_VISIBLE_DEVICES=0 python simulate.py parity "$out"
CUDA_VISIBLE_DEVICES=0 python simulate.py bank "$out" > "$out/bank.log" &
bank_pid=$!
CUDA_VISIBLE_DEVICES=1 python simulate.py yield "$out" > "$out/yield.log" &
yield_pid=$!
wait "$bank_pid"
wait "$yield_pid"
python evaluate.py "$out"
CUDA_VISIBLE_DEVICES=0 python interventions.py controls "$out" > "$out/controls.log" &
control_pid=$!
CUDA_VISIBLE_DEVICES=1 python interventions.py reset "$out" > "$out/reset.log" &
reset_pid=$!
wait "$control_pid"
wait "$reset_pid"
python audit.py "$out"
```

A single device also works by running the tasks sequentially on device 0. Run the parity test before the sweeps. It checks the eight state arrays against the repository integrator at one-second checkpoints. The forced-angle fixture is a separate numerical intervention and bypasses equilibrium, with unobserved constraint reactions.

## Outputs

- `kernel.py` specializes the reference constitutive law, geometry and friction update. `simulate.py` loads `../../configs/fitted/arm-v2-120826.json` and records its SHA-256 in the metadata.
- `inputs.npz` stores the preparation parameters, coefficient perturbations and commands. `full-*.npz` rows are 768 library, 192 independent nominal and 192 paired perturbed histories. `relaxed-*.npz` repeats the library with initial branch states set to zero. Pose channels give link-end positions in mm followed by rotation vectors in radians. Rest, accumulated path and strain-like memory fields use radians. Sampling is 5 Hz after 240 Hz integration.
- `yield.npz` has ten preparations, 189 parameter-grid rows and 160 off-grid rows per amplitude. Copies start independently from the relaxed state. Each pair shares bending yield and rate multipliers. There is no shared plastic state across specimens.
- `evaluate.py` creates design, readout and calibration CSV files, case archives and `summary.json`. The extra 1° programming score is for a separate reset copy. It differs from counterbending the observed arm.
- `controls.npz` varies relaxation times with and without bending flow. `reset.npz` compares prescribed counterbends after a fresh readout, using the off-grid parameters. Nominal, low, moderate, high and selected policies use different calibrations. The calibrated policy fixes 25° and 29° from the original design analysis. `audit.json` checks consistency and reports paired intervals, the exploratory nearest-history diagnostic and the unsaturated scalar inverse check. The cutoff uses the 123rd of 128 sorted distances. No trials are excluded.
- All pseudorandom seeds live in the scripts. Use the same readout noise on paired comparisons. Timing results depend on the local processor and BLAS configuration. Case files store a mix of true rest vectors in radians and analysis estimates in degrees, as specified in the generating expressions. In particular, `read_cases.npz` estimates use degrees, while `controls.npz` and `reset.npz` use radians.

## Refit

Set the config path in `simulate.py` to a new fitted profile. Review the specialization checks in `kernel.py`, especially the fixed hardening and recovery assumptions, 19 joints, bending populations and two branch states. Recheck the time step, readout stations, accessible angles and profile bounds for the scalar inverse. Rerun parity and all studies, then compare the newly selected amplitudes in `summary.json` with the fixed policies in `interventions.py` and `audit.py`. Update the study design deliberately if the profile or sensing conditions change. No history from the archived arm should be reused as a calibration of a different arm.

## Follow-up on marker placement

After the main runs, use `python placement.py "$out"` on one GPU. This replays the library with all link poses, chooses a replacement for link index 10 by analytic affine risk on the 768 nominal histories, and recomputes the 160 homing trials with paired slot noise. The 0.40 mm separation of index 18 from the tip excludes that location from the search. The experiment tests virtual pose availability and does not establish physical marker clearance. It was motivated by spatial errors in the existing cohort. A second run uses 160 fresh preparations and noise realizations with the same calibration pairs. Its results are conditional on those pairs.
