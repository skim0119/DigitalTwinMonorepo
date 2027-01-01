# Cross-session transfer pilot

Work in progress. [Whole-body acquisition](../whole-body-kinematic/README.md)
provides the masked recordings. The local [neural material study](../../numeric-rigidlink/research/neural_material/README.md)
provides the frozen Case 13 simulator. This pilot learns an output correction,
leaving the joint law unchanged.

## Findings

Mean held-out trajectory tip RMSE in mm. Each row uses the same target splits.
The source is the earlier 320 trajectories unless marked 170 (matching cap range).

| Later runs | Twin gain | Direct target only | Hybrid target only | Pooled direct | Pooled hybrid | Direct 170 + later | Hybrid 170 + later |
|---:|---:|---:|---:|---:|---:|---:|---:|
|0|26.62|—|—|24.36|22.17|22.72|22.58|
|4|24.48|35.05|29.34|24.22|22.10|22.51|22.47|
|8|24.32|29.94|27.61|24.10|22.04|22.35|22.37|
|16|24.15|27.63|25.97|23.88|21.94|22.10|22.15|
|32|24.09|24.96|24.76|23.50|21.77|21.63|21.79|
|64|24.09|22.77|23.44|22.91|21.53|21.03|21.40|
|80|24.09|22.10|22.88|22.65|21.42|20.76|21.18|

At eight later runs, pooling reduced hybrid error by 5.57 mm compared with
fitting the same residual on target only (paired 95% bootstrap interval
4.10–7.09). The pooled hybrid beat the 320-source pooled direct fit by
2.06 mm (0.25–3.92), but its advantage over the 170-source direct fit
was 0.31 mm (−1.83 to 2.59). Extra high-load data changed the comparison.
The 320-source hybrid already achieved 22.17 mm without target training.
Refitting its readout on eight targets with a penalty toward the source
weights raised error to 26.11 mm. Freezing the residual and adjusting
only the twin gain gave 22.54 mm. Neither supports a gain from fast adaptation.

## Protocol and limits

* Use the 170 and 150 earlier report entries and the later random 100.
  All 420 command arrays are distinct. The first 170 cover 0.5–2 kgf,
  the next 150 cover 2.5–3.5 kgf. The target has 25 trials per cap
  at 0.5, 1, 1.5 and 2 kgf. Session, load distribution, rig changes
  and trajectory design can be confounded. There is no independent arm replicate.
* Start at the first active valid base and tip observation. Use aligned
  measured motor loads throughout, including gaps in pose coverage. Score
  valid base-relative tip marker displacements including the zero start.
  No subsequent tip observation enters prediction. The twin uses a 90°
  base yaw, link 18, an approximate constant initial bend, relaxed memory,
  no marker offset and 240 Hz maximum-step integration. The gain control
  minimizes calibration mean squared error over 0.8, 1 and 1.2 times load.
  This is a limited calibration of a previously fitted model.
* A direct predictor and an additive twin residual share 24 load features
  (relative to initial, two exponential filters and running maxima) and
  128 fixed random tanh units conditioned also on the initial tip.
  Only linear readouts train. Each trajectory contributes its mean squared
  error plus a single global ridge penalty of 0.1 times squared weight norm.
  Pooled fits sum source and target sufficient statistics. Columns ending
  in 170 or 320 in scores.csv use target loss with ridge centered on source
  weights, excluding source loss. Suffix 0 uses only target training.
* Ten randomized five-fold splits hold out 20 entire target trajectories
  per fold and nest equal counts per cap. Average Euclidean RMSE per
  trajectory, then across repeats. Bootstrap 100 trajectory IDs after
  averaging paired differences over repeats. Intervals condition on these
  predictions and omit retraining, arm and session uncertainty. Exploratory
  comparisons share target data. Reserve fresh arms for confirmation.

## Local reproduction

Run from the checkout with SG2T mounted. The private Case 13 snapshot under
`data/output/case13-20261215` and the local neural_material engine and compiled
material.so are required for replay and are outside this commit. The last two
steps need only the derived cache, NumPy and Matplotlib. Private results go
to `data/transfer-learning/`.

    .venv/bin/python research/transfer-learning/replay.py
    VECLIB_MAXIMUM_THREADS=1 .venv/bin/python research/transfer-learning/evaluate.py
    MPLBACKEND=Agg .venv/bin/python research/transfer-learning/plot.py
