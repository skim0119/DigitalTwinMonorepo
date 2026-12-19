# Tendon-local spiking feedback on two six-sphere paths

[Animation](local.mp4) · [Evaluation](local_results.csv) · [Grid search](local_tuning.csv) · [Geometry](FIELD.md)

The local reflex reduced time-integrated contact load in 64 of 64 paired
runs. Its median peak load was slightly lower, with more corrective travel.
The ablation gives no evidence that lateral inhibition caused this improvement.

## Paired comparison

Numbers are medians over 32 gauge-noise draws per path, except for the
deterministic passive case. Peak is the maximum over time of the sum of
six normal force magnitudes. Impulse integrates that sum at 400 Hz.
Travel sums absolute changes in the six reflex corrections at 100 Hz.
It excludes nominal CPG movement and is not a measure of energy.
Maximum tip deviation is 3D separation from the free tip at matching time.

| Path | Controller | Peak N | Impulse N s | Travel mm | Max tip mm | End tip mm |
|---|---|---:|---:|---:|---:|---:|
| Figure eight | Off | 0.815 | 1.341 | 0 | 24.70 | 0.07 |
| | Current shared | 0.632 | 1.100 | 43.73 | 32.40 | 2.35 |
| | Local | 0.597 | 0.805 | 97.26 | 35.13 | 0.79 |
| | Local without inhibition | 0.597 | 0.805 | 97.26 | 35.13 | 0.79 |
| | Strong inhibition | 0.648 | 0.780 | 103.51 | 33.79 | 0.83 |
| Asymmetric loop | Off | 1.543 | 1.500 | 0 | 43.98 | 0.002 |
| | Current shared | 0.780 | 1.145 | 36.90 | 42.83 | 0.29 |
| | Local | 0.743 | 0.851 | 101.01 | 42.79 | 0.38 |
| | Local without inhibition | 0.743 | 0.851 | 101.01 | 42.79 | 0.38 |
| | Strong inhibition | 0.755 | 0.874 | 101.03 | 42.60 | 0.41 |

Peak improved in 24/32 figure eights and 31/32 asymmetric loops. All local
runs ended unloaded. Neither primary controller paid out in clear trials.
Maximum separation increased on the figure eight. Median time with multiple
contacts fell from 190 to 72.5 ms and from 52.5 to 0 ms, respectively.

## Circuit and ablations

The 120-cell CPG, command readout, arm, 20 ms gauge delay and free tension
references are shared. For each tendon i, positive excess tension drives
its LIF sensory cell S with the original leak, 0.09 N deadband, 0.16 threshold
and four-bin refractory period. There is no phase projection of the reflex,
no global coincidence gain and no continuous error input to the motor cells.

At 100 Hz each of six E cells receives 1.1 times its local sensory trace
(retention 0.55). The I cell receives 1.1 times the previous E spike. Both
cell types retain 0.8 of voltage, floor at zero and reset at threshold 1.
Each I spike feeds a trace with retention 0.7, subtracted from the two
adjacent E cells on the cyclic tendon array with weight 0.1. Only E_i
increments tendon i's target by 6 mm, with exponential decay time 0.22 s
and a 12 mm cap. The same two 50 ms followers and slew limit as the
current model smooth each target separately before subtraction from nominal
shortening. The global reflex retains its original settings.

- With weight 0.1 all 940 local sensory events passed through E unchanged.
  Disabling inhibition yielded identical six-channel payouts, even after
  independently tuning the uncoupled model. A direct spike-to-filter
  controller therefore suffices on these trials. Weight 0.8 altered all 64
  trials and raised both median peaks, though figure-eight impulse fell.
- Feeding the original absolute residual into the local channels produced
  sustained release. An unloaded tendon can generate another spike. Median
  endpoint errors exceeded 71 mm on both paths, so low load alone is
  misleading. The main comparison changes both encoding and mapping.
- No surrogate gradients were used. A direct search evaluated 288 hard-spike
  configurations on both paths with seed offsets 1000–1003. The mean score
  weights passive-normalized peak, impulse and max tip separation by
  0.45, 0.35 and 0.20, plus 0.01 times endpoint mm, 0.001 times travel mm
  and 0.05 per mm of peak release above 5 mm. The grid was expanded after
  the first comparison. This is exploratory. Evaluation uses offsets 0–31
  added to 29134, disjoint from tuning, on the same paths and layout.
  The current model was frozen. No claim of generalization to new geometry
  or hardware follows from these tests.

## Reproduce

Use the presentation dependencies in PRESENTATION.md. Run from deployment_loihi.
The video shows seed offset zero, with S/E/I rasters in tendon order, six
release bars in mm and a shared movement raster. The summary uses that
trial's peak loads. No Loihi or physical arm is involved.

```sh
mkdir -p build
c++ -O3 -std=c++17 -shared -fPIC paths.cpp -o build/paths.so
c++ -DPRESENTATION_LIGHT -O3 -std=c++17 -shared -fPIC ../../../numeric-rigidlink/research/reactive-compliance/render.cpp -o build/render.so
.venv/bin/python local_study.py
.venv/bin/python verify_local.py
/usr/bin/python3 present.py --local
```
