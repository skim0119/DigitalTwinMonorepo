# Can arm-v2 be parked straight by estimating residual strain?

Two arms can have identical visible geometry and different subsequent motion under the same measured tensions. These experiments start the fitted arm straight, vary its hidden joint reference rotations, and measure whether observations after release distinguish those starts. The homing objective is a straight, unloaded centerline **and** small residual rotation throughout the arm. A tip on the base axis is insufficient.

## Plant and observations

All trajectories use the repository's [arm-v2 fit](../../numeric-rigidlink/configs/fitted/arm-v2-120826.json), the overdamped SO(3) solver, and its original 240 substeps/s. Both predictor and synthetic truth evolve all 19 reference rotations, both Maxwell branches, slip direction, softening and fold histories. The source of the fitted coefficients is commit `d506b94`. The filter changes the initial state alone. Every candidate control starts from a copy of the current twin.

The orientation imposed at the start is identity at every joint. For a postulated reference P and actual rotation Q, the elastic strain is log(P⁻¹Q). Maxwell memories start at zero unless explicitly perturbed. This models a straight fixture at release with relaxed branches. A hand-straightened, preloaded laboratory arm may have quite different transient and friction histories.

The three observed quantities are base-relative 3D positions at the ends of links 3, 11 and 20 (L1, L3 and tip proxies). No filter reads the synthetic truth's reference rotations. Ground truth is available only for scoring. The full-centerline straightness score is the maximum distance of any link end from its nominal straight position. Residual strain is reported as the RMS over joints of the norm of log(P), in degrees per joint. This angular measure is specific to the rigid-link discretization.

## Estimating the hidden state

[study.py](study.py) uses four coefficients in degrees. At normalized joint index x, the initial bend about each local transverse axis is a(1−x) + b x³. Twist starts at zero. Each coefficient has an independent zero-mean 4° Gaussian prior. Five nonlinear replays (nominal and four 0.1° perturbations) supply a local observation Jacobian H for every sample. For displacement residual r, add HᵀH/σ² to the precision and Hᵀr/σ² to the information vector. Solving the resulting four-dimensional system after each observation gives the conditional mean. A nonlinear replay from the inferred initial state recovers the current state, including plastic flow during past commands. This implementation uses a fixed linearization about zero for parameter inference. It is an offline prototype of a recursive estimator.

The 4 s synthetic identification window samples every 0.5 s. It alternates unloading with 4 N pulses on three channels. Independent Gaussian observation noise has SD 0.5 mm per coordinate. A subsequent 2 s maneuver on a fourth channel is withheld. The synthetic truth includes a localized distal perturbation outside the assumed basis. The table uses seed 17.

| Held-out 3D position RMS | L1 | L3 | Tip |
|---|---:|---:|---:|
| Zero initial plasticity | 0.63 mm | 7.43 mm | 16.09 mm |
| Estimated initial plasticity | 0.04 mm | 0.22 mm | 0.80 mm |

The estimated initial reference field still differed from truth by 0.65° RMS per joint. The distal y coefficient was −4.23° for a true basis contribution of −2.80°. Predicting a later maneuver is an easier test than recovering the internal field.

### How much information do the markers provide?

[identifiability.py](identifiability.py) compares equal-duration unload and probe histories. At the straight nominal state, singular values of the probe Jacobian using all three markers were 50.60, 47.76, 0.56 and 0.51 mm/degree. The smallest singular value fell to 0.22 with the tip alone. For passive release with all markers it was 0.56. In this example release supplied most of the information. The chosen pulses did not improve the weakest direction. This rank result applies to the four-mode model at this operating point.

Across 32 observation-noise draws on one in-basis strain field, the probe's coefficient RMSE was 0.03°, 0.03°, 0.93° and 1.01° (proximal x/y, distal x/y). Giving the synthetic truth 1° of unmodeled distal x memory in the second Maxwell branch raised distal x error to 2.92°. Adding that branch amplitude as a fifth unknown reduced the error to 1.14°, with memory-amplitude RMSE 0.20°. This controlled ablation isolates a single nuisance mode. It leaves open the effects of arbitrary transient histories, torsion, marker placement and load bias.

## Held-out measured motion

[replay_recording.py](replay_recording.py) reads the existing Dec 10 forward-validation recordings. Each case uses rounds 1–3, collected without re-homing between these trials. It registers displacement against the median marker positions from 0.5–1.0 s. It transforms synchronized marker and base poses to the model frame using the arm-v2 fitter yaw (1.73134 radians), approximates each marker by its link end and uses the native controller log with the fitter's native-to-model permutation (0, 2, 1, 3, 4, 5). All six measured loads in kgf are converted to N and held until the next sample. This preserves small signed sensor offsets. Marker samples more than 0.12 s from the evaluation time are omitted.

The estimate uses positions every 0.5 s in (1, 11] s with nominal σ = 1 mm. Forecasts over (11, 21] s receive only measured loads. Both models use the same straight initial geometry, zero initial Maxwell memory and displacement registration. The score is RMS 3D **tip displacement error** on the future window. The first round is shown individually to make the baseline comparison explicit.

| Round 1 recording | Hold last observed pose | Zero-reference twin | Filtered twin |
|---|---:|---:|---:|
| Crossed loop | 23.63 mm | 7.60 mm | 9.73 mm |
| Reverse loop | 13.86 mm | 7.60 mm | 9.47 mm |
| Two lobe | 22.58 mm | 21.24 mm | 19.63 mm |
| Wide sweep | 26.70 mm | 100.55 mm | 80.08 mm |

In the first wide sweep the estimated twin predicted about 140 mm of x displacement at peak, while the arm traveled about 60 mm. This component-level disagreement persists after the initial-state correction.

![Recorded and predicted base-relative tip displacement in the wide sweep](wide-sweep.png)

The next two rounds used the same time windows and estimator settings. Values below are zero-reference → filtered tip RMS error in mm.

| Recording | Round 2 | Round 3 |
|---|---:|---:|
| Crossed loop | 8.48 → 6.45 | 9.33 → 5.86 |
| Reverse loop | 12.60 → 11.57 | 7.54 → 7.54 |
| Two lobe | 19.90 → 18.83 | 16.28 → 15.30 |
| Wide sweep | 97.74 → 83.85 | 90.88 → 84.24 |

The filter improved 9 of 12 forecasts, worsened 2 and tied 1. On all three wide sweeps the last observed tip position predicted the future better than either twin (23.46–26.70 mm RMS). These repeated runs share an arm and loading history. They do not establish synchronization on the physical arm. In three first-round trials, the linearization left three coefficient SDs essentially at their 4° prior. On the wide sweep it inferred a 12.7° distal coefficient, far outside the perturbation used to obtain the Jacobian. Initial posture, marker offsets that rotate with each body, joint stiction, force calibration and model discrepancy can all appear as initial strain in this replay. The recordings supply no reference-strain labels. The synthetic sensor noise and the replay's 1 mm likelihood scale are assumptions.

## Parking and verification

The controller enumerates release and one pulse on each model tendon. Each pulse ramps up over 1 s, holds for 14 s, ramps down over 1 s and releases for 16 s. The estimated twin scores the terminal state by (rest RMS / 0.05°)² + (maximum shape error / 2 mm)². These scales weight the search. They are not achieved tolerances. The four-mode study tests peaks of 24 and 40 N. It assimilates a new noisy endpoint and the intervening observation history before selecting the second action. An equally long zero-load trajectory is the control. All channels in simulation output are zero-based model channels. The search amplitudes are numerical experiments only.

[history_bank.py](history_bank.py) tests a discrete Bayesian alternative when prior loading histories are available. Twelve hypotheses are generated by loading each tendon at 32 or 40 N for 16 s, transferring the resulting plastic reference to a straight state and resetting the other histories. Truth uses 38 N on tendon 1, outside the bank. Each particle evolves under the full solver. Gaussian marker likelihoods accumulate in log space after each probe and after each parking action. After the first 4 s, the most probable prior was the wrong channel with weight 0.135. The filter then alternated 4 s release and 4 N diagnostic intervals. It requires two consecutive updates with maximum posterior weight ≥0.90 and a one-step-ahead RMS marker innovation ≤1.5 mm. At 44 s it selected the correct channel and the nearest bank amplitude (40 N) with weight 0.987 and innovation 0.76 mm. These thresholds are study assumptions. The weight is conditional on the library. Planning uses the most probable particle and includes a 32 N candidate. This bank represents uncertainty about which prior pulse occurred. It cannot represent arbitrary combinations of past pulls.

### Numerical parking result

For the four-mode experiment the selected action was a 24 N pulse on model channel 4 in both rounds. After a further **120 s under zero load**, the endpoints were:

| Policy | Rest RMS | Maximum centerline error |
|---|---:|---:|
| Passive release for the same duration | 1.659° | 25.33 mm |
| Two estimated-state parking actions, then release | 1.409° | 23.74 mm |

The roughly 15% reduction in residual rotation came with a 1.59 mm improvement in settled centerline error. Immediately after the second 16 s release, the controlled arm was *less* straight than the passive arm (28.79 versus 24.99 mm). Even the settled controlled arm was far from home. This is one synthetic initial condition and a finite action library. It establishes neither an optimal controller nor a lower bound on achievable strain.

The discrete history-bank controller selected passive release in both rounds with the 16 s terminal shape cost. After the extra 120 s, maximum centerline error was just 1.41 mm, yet the original 0.530° RMS plastic reference remained. This physically generated reference field is an example where the visible arm can be close to straight with substantial residual joint rotation.

Changing only the bank planner's shape score gave a better result on this initial condition. With `--reference-shape`, the candidate still runs the full nonlinear pulse. For scoring, it then computes forward kinematics with each joint at its estimated plastic reference. This approximates the settled geometry and omits gravity and residual elastic loads in the score. The truth and verification replay retain gravity, Maxwell memory and all fitted mechanics.

| History-bank policy after identification | Rest RMS after 120 s extra release | Maximum centerline error at that time |
|---|---:|---:|
| Passive release / 16 s shape-cost planner | 0.530° | 1.41 mm |
| Stress-free shape-cost planner | 0.226° | 0.97 mm |

The second policy chose 32 N on channel 4 followed by 24 N on channel 0. The first action produced nearly all of the reduction in plasticity. After the second 16 s release the centerline error was still 43.76 mm. After the extra 120 s the reduction in plastic reference relative to passive was 57%, and the maximum centerline error was below 1 mm. This single synthetic success depends on a plausible underlying history being represented by the particle bank and sufficient time for transient relaxation.

### What would justify a physical home?

A physical implementation needs two acceptance decisions.

1. **Accept the twin for control.** Predict a fresh load direction and its release before assimilating that segment. Require repeatable agreement at L1, L3 and tip under measured six-channel tensions, accounting for measurement noise and inter-trial differences. Track rest and Maxwell uncertainty together. If several plausible hidden states fit the markers, simulate the next diagnostic input for each and favor one that separates their marker forecasts while adding little plastic flow. The release-only comparison provides a low-cost first candidate. In the wide-sweep recording, holding the last pose beat both models. This trace fails a practical synchronization check.
2. **Accept the parked state.** After unloading to a specified reproducible preload, measure the centerline and check late drift over successive dwell windows. Verify a small independent probe and release. Require both a shape tolerance and an upper uncertainty bound on residual angle, with thresholds set by the experiment's repeatability and intended use. A laboratory preload must be included in the target equilibrium. The simulations above use 0 N. Sparse markers alone cannot certify every joint's reference angle. A calibrated distributed shape observation or repeated independent loading directions would strengthen that bound.

For a nonstraight target, replace the straight centerline in the terminal shape cost by the desired centerline, retain a separate rest-state cost, and specify whether the arm must hold that shape after release or under sustained tension. The desired pair of shape and rest field must be reachable under the available unilateral tendon loads. Sub-yield actions can expose the hidden state while leaving its plastic reference unchanged. Changing that reference requires yield in the intended direction. A tolerance-defined home and a verified release response are experimentally testable goals.

## Reproduce

Run inside this directory with the repository Python environment or an environment containing NumPy and SciPy. The experiment imports the tracked solver directly. No simulator service is needed.

```sh
python identifiability.py
python study.py --seed 17 --workers 4
python history_bank.py
python history_bank.py --reference-shape
python replay_recording.py ../../data/experimental/arm-v2/forward-validation-dec10/*/round-[123].csv
```

The last command requires the local arm-v2 measurement dataset, including the matching controller logs. To regenerate the figure, pass only the wide-sweep round-1 CSV and add `--plot wide-sweep.png` (requires Matplotlib). It reports all three marker errors. The other commands are self-contained within the checkout. No command in this workspace drives motors.
