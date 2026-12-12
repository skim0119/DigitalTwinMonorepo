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

## Six-tendon study

Use the same environment, directory, fitted profile and fresh output folder as above. These are offline trajectories. The force ranges were selected for numerical experiments. They are not limits for hardware. Allow separate filenames for each task.

```sh
set -eu
python loop.py oracle "$out"
python loop.py train "$out"
python envelope.py "$out" > "$out/dose.log"
python control.py program "$out"
python control.py home "$out"
for task in home program
do
    python counterfactual.py "$task" "$out"
    python adaptive.py "$task" "$out"
    python confirm.py "$task" "$out"
    python capped.py "$task" "$out"
    python screen.py "$task" "$out"
done
```

The two task chains can use independent GPUs once the training and target files exist. Program control creates the targets. The first 48 rows in the oracle file use prescribed preparations, the next 48 are tendon driven. Preparation seed 521 is for development only. The training archive comprises four successive 60 s observation windows on 768 independent histories. The two evaluation tasks share histories and noise by design.

- Control rows in blocks of 48 are nominal affine replacement, shifted replacement, shifted propagation and shifted exact model. Counterfactual rows are passive, one correction, a simple policy, replacement, then the replacement sequence replayed without plasticity and with relaxation also disabled. Adaptive uses an ensemble initialized by the same affine map.
- Confirm (seeds 52097/52098) contains feedback, propagation, one correction and passive or direct replay. Capped (52103/52104) limits total simulated input to 33 N including preparation, ranks only 37 of 49 options and appends full knowledge and propagation with the estimated initial reference zeroed. Its cost and prediction arrays follow feedback, propagation, full knowledge and zeroed reference order. The controller never receives the preparation or true coefficients in the observer groups.
- Screen replays all six restricted groups and then replays feedback commands on two material variants. It verifies unchanged reference and pose outputs against the original plant simulations. Center distance divided by the sum of radii for link pairs at least four indices apart is a coarse diagnostic sampled at 1 Hz. Self-contact dynamics are absent.
- For closed-loop files, rest, q and poses index decision boundary (including the initial read) then case. The final arrays start with case and include an extra 180 s of release with poses every 10 s. Angles are in radians. Positions are in mm. Panel scores use the square root of the mean squared vector norm, averaged over cases and, for reference errors, joints.


For a separate stopping test run `python stopping.py home "$out"` and `python stopping.py program "$out"` after training and target generation. Seeds 52233 and 52234 are independent of the pilot and earlier comparisons. The four groups use four opportunities, early stopping, two opportunities and three opportunities, with subsequent idle slots. On the original 48 development cases the minimum root mean square reference error on the prefix ending before predicted improvement first fell to the tested margin selected 0.02 degrees for home and 0.01 for program from 0, .005, .01, .02, .03, .04, .05, .075, .10, .125, .15, .20 and .25. These are empirical thresholds. The new comparison propagates all idle periods in the simulator.


## Mechanical homing limits

Run after the six-tendon study, in the same output directory. Use one device for fixture and the other for tendon if desired.

```sh
for cohort in fixture tendon
do
    python authority.py "$cohort" base "$out"
    python authority.py "$cohort" fine "$out"
done
python threshold.py "$out"
```

The fixture cohort uses the 48 nominal histories from the original comparison. The tendon cohort uses the 48 shifted histories of the restricted study. Comparisons of controllers are paired within a cohort. Every decision uses perfect knowledge and the same 20 s pulse, 5 s prediction tail and 60 s actual release. The basic 37 options include idle. For each of the best two non-idle inputs, shift the position between adjacent routes by 0, ±1/8 or ±1/4 of the interval and force by 0 or ±3 N, clipping totals at 33 N. Omit the original pair, allowing duplicates at saturation. The 28 extra evaluations extend the coarse set. Four and eight decisions are compared at the same decision boundaries. An extra 180 s of unloading at each comparison point is simulated on a copy. Maxima in peak and tested are last-joint rotation angle, absolute elastic twist and elastic bend, in radians. They cover the executed 80 s slots and all sampled 25 s predictions, respectively. The 1 Hz distance screen covers the executed slots.

The separate threshold study checks a scalar bound against the same 3-D kernel with prescribed angles for a synthetic 2° initial reference at the last joint. The selected angle is adjusted by bisection on the final crossing step. The comparison with six single-route 33 N pulses on 48 fixture preparations is a numerical challenge to the controller's limited commands, with rows indexed by preparation then routing order. The two columns use 20 s and 60 s pulses. They include 60 s of unloaded evolution. This is a mathematical stress test, with no physical loading recommendations.


Two secondary diagnostics follow. Run `python followup.py rescue "$out"` and `python followup.py feedback "$out"` after the other scripts. The first conditions on long pulls that generated distal plastic travel and compares a 60 s pull plus 60 s unload with matched idle from the same state. Each then receives eight refined decisions. These selected route-history pairs may repeat a history. Keep proximity flags and avoid population inference. The second holds the observation model, seed, ensemble and preparation fixed from the restricted homing test while allowing finer commands. It measures whether the improvement with exact state transfers to observation feedback.

