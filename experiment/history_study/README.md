# Predicting a reversal after a change in bend direction

The December 16 SpiRob study compares causal forecasts from a frozen Case 13 model, a reduced rest-bend observer and simpler alternatives. The primary experimental question and matching thresholds were frozen in [protocol.md](protocol.md) at acquisition revision `c23e74d`. The observer was run offline. Only the force controller and motion guards ran on hardware.

## Reproduction

Use the supplied arm-history package or a repository checkout and the original raw directory with its SHA256SUMS file. Python 3.11, NumPy, SciPy, Matplotlib, Bash and a C++17 compiler suffice. The analysis requires no network, ROS, GPU or arm after installing dependencies. The package does not supply Python wheels or a compiler. Run from the root of the unpacked package.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r experiment/history_study/requirements.txt
PYTHON="$PWD/.venv/bin/python" bash experiment/history_study/reproduce.sh
```

For a separate working directory containing raw/, pass that directory as the first argument to reproduce.sh. The script compiles material.so locally, writes outputs to the working directory and reruns each prediction from a prefix of the raw log. Reference tables in the package are separate. Keep Python assertions enabled. Run this script on an analysis host. The hardware entry point is unnecessary for reproduction.

## Experiment

The two motors in a preparation rose together from 0.10 to 0.33 kgf and returned over three 1.6 s phases including the dwell. R uses native motor channels 1 and 4. L uses 2 and 3. Six seconds at preload followed. The test motion X uses M0 then M5. Y reverses their order. The first target rises to 0.33 kgf in 1.3 s and holds for 1.4 s. Over 2 s the first motor releases as the second rises to 0.25 kgf. After 1.4 s the second returns to preload over 1.6 s. Recovery lasts 6 s. Actual targets include the guard's attenuation. See the recording's schedule and sample records.

Each complete block has each condition once. Every condition occupies every ordinal position once and every distinct ordered transition occurs once within the four planned blocks. The first recording includes one complete block, three more complete trials and a marker timeout during the last trial of block 2. The recovery file documents the return to preload. The second recording contains blocks 2 through 4. We analyze all 19 complete trials and report the 16 trials in complete blocks separately. Interruption changes carryover. The balanced design describes the planned order. All repeats came from one arm.

## Coordinates, initialization and prediction

- The body order is base, L1, L3 and the marker one cylinder short of the end. Each pose is expressed relative to the base using that same frame. Receipt times are monotonic controller times. Each fresh pose is counted once. Repeated control samples with the same pose cannot add information.
- The pretrial registration uses the last 250 frames of the baseline in each recording. We fit three bend knots per axis to L3 and distal positions with a 5 mm per radian regularizer. Marker offsets and rotations are registered at indices 10 and 18. The model-to-base yaw is 99.19863 degrees. This accounts for the initial bend without independently measuring residual stress. Registration is identical across methods within a recording.
- The fixed forecast carries all 19 joint states and actual past loads. The observer also updates two coefficients per bending axis, constant and linear along the arm, using L3 and tip positions in each 10.8 s prefix. It solves two regularized Gauss-Newton steps with a 4 mm position scale, 0.55 degree prior per coefficient and a 0.12 degree finite difference. The correction changes the incoming reference, holding the initial geometry and Maxwell state fixed. It then propagates the prefix again. Between prefixes the model propagates past measured loads with no position updates. No parameter was fitted to a future trial.
- Forecasts begin at the last control sample of the six-second hold. They use nominal commands passed through a 0.55 s first-order lag initialized at the last available load. Integration uses a maximum step of 1/240 s. Replay rows use future measured loads and are diagnostics only. The solver receives newtons in channel order 0, 2, 1, 3, 4, 5. Archive loads remain in native order and kgf.
- For each trial, linearly interpolate the prediction to the timestamps of fresh measurements and take the square root of the mean squared Euclidean tip distance. Average those values equally across trials. The last 2 s metric uses 11.7 through 13.7 s. Separate exploratory comparisons and plots use a 20 ms grid. The group overlay subtracts the same measured starting point for all methods. The manuscript's lateral displacement panel subtracts each trace's own initial point.
- The shape reset fits the current L3 and tip positions with the same mount offsets and initializes relaxed states. Mean bias adds the preceding prefix's mean 3D residual to the fixed path. Shift translates the fixed path to the median tip in the last half second. A previous trajectory is translated to that same point. Each historical comparator uses the preceding complete numbered block. For block 2 this always means block 1, including after the interruption.

## Interpretation and file guide

The observer improves over fixed propagation and a relaxed geometry reset. It does not establish a distinct plastic state. None of nine within-block opposite-preparation pairs passed the pose thresholds. Modeled flow stayed zero. The simple shifted trajectory was close and the previous matching displacement was more accurate on average in blocks 2 through 4.

| Output | Contents |
|---|---|
| comparison.csv | Cohort means, medians, wins and paired mean differences. Positive differences favor the observer. |
| scores.csv and predictions.npz | Per-trial 3D errors and trajectories. Keys begin with recording, block and condition, e.g. 2_b3_LY. |
| pairs.csv and repeat.csv | Starting differences and between-path distances for opposite and same preparations. |
| states.csv | Reference updates, peak strain divided by first bend onset and integrated modeled flow. |
| controls.csv and controls.npz | Exploratory preload equilibration, short observation window, deletion of internal states and nearest-start retrieval. |
| quality.csv, direction.csv and within.csv | Sampling, signed lateral return and exploratory within-preparation comparisons. |
| run1.npz, run2.npz and export.json | Convenience exports with separate pose and control time axes. |
| overlay.pdf, errors.pdf and trials.pdf | Balanced overlays, comparison on the 12 balanced repeats, and all completed trials. |
| validation.log | Prefix-only reproduction of all primary model and history forecasts including translation checks. |

The cohort names all, balanced and later refer to 19, 16 and 12 trials. The first block has four first exposures to the four combinations. All repeats includes 15 trials, including the three additional ones before the stop. Same-run repeats uses eight trials in blocks 3 and 4. The translation, nearest-start selection, time-grid checks, signed return and internal-state deletions are post hoc. The observer and its flow-disabled counterpart were specified before collection.

For reuse, index xyz_mm and xyzw at pose_index to obtain the last available pose at each control time. Pose timestamps and control timestamps have a shared origin. Only new frames get a positive weight. A pose older than 100 ms is marked lost. A pose aged 50 to 100 ms or a fresh frame following a gap longer than 100 ms is marked uncertain. Fresh uncertain frames receive 0.25 and other fresh valid frames receive 1. These conservative training masks are separate from the primary fresh-frame analysis. The reader checks for large orientation jumps before handling quaternion sign continuity. No physical rotation reversal was detected. completed_trial identifies the full episodes, including preparations, and excludes the interrupted trial and baseline.
