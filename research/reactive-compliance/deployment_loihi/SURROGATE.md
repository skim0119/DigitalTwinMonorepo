# Surrogate gradients for six-tendon compliance

[Four-way video](surrogate.mp4) · [Training](sg_training.csv) · [Main test](sg_results.csv) · [Replication](sg_replication.csv)

The shared E–I controller had the lowest mean test objective. Training
reduced median impulse slightly relative to the fixed local controller,
while increasing tracking error and tendon travel. The six-cell direct
reflex reproduced the fixed local commands exactly in all 64 primary tests.

## Main comparison

Each row gives medians over 32 paired noise seeds on the same [six-sphere
field](FIELD.md). All use hard spikes, identical movement CPGs, 20 ms
sensing delay, 0.04 N gauge noise, free references and actuator filters.
Only the reflex differs. Neither Loihi nor physical motors were used.

| Path | Reflex | Peak N | Impulse N s | 3D RMS mm | Total travel mm | Reflex travel mm |
|---|---|---:|---:|---:|---:|---:|
| Figure eight | Shared E–I | 0.629 | 1.099 | 12.27 | 293.73 | 44.20 |
| | Local E–I | 0.599 | 0.804 | 14.32 | 334.24 | 99.14 |
| | Six sensory | 0.599 | 0.804 | 14.32 | 334.24 | 99.14 |
| | Trained local | 0.587 | 0.780 | 14.69 | 339.50 | 101.08 |
| Asymmetric loop | Shared E–I | 0.779 | 1.145 | 12.41 | 264.87 | 36.79 |
| | Local E–I | 0.740 | 0.852 | 14.94 | 302.69 | 101.04 |
| | Six sensory | 0.740 | 0.852 | 14.94 | 302.69 | 101.04 |
| | Trained local | 0.725 | 0.831 | 15.44 | 311.08 | 107.30 |

The trained model beat fixed local on peak in 44/64 trials and impulse in
53/64, but on combined loss in just 26/64. All four ended unloaded, with
zero false payout on clear controls. The figure-eight mean peak was
0.636 N trained versus 0.630 N shared despite the lower trained median.
The video uses the first test seed, shows cumulative travel and RMS, and
retains the trained I raster even when its outgoing weight is zero.

## Objective and units

For each six-second cycle we minimize

    L = .25 P + .25 J + .20 R/15 + .10 D/5 + .10 T/350 + .10 C/80

P is maximum summed normal load (N), J its time integral (N s), both at
400 Hz. R is RMS Euclidean tip separation from the unobstructed motion
at matching time and D is final separation (mm). T sums absolute changes
in the actual six tendon length commands between successive 100 Hz bins.
C does the same for the corrective release alone. Both are in mm, without
a wraparound or setup move. C measures variation in the reflex signal.
It cannot simply be added to the travel of the free motion. No energy
consumption is inferred. We chose these scales and weights for exploration.

## Training and checks

The [fixed local network](LOCAL.md) starts from a gain of 6 mm, 0.22 s
decay, 0.1 lateral inhibition, 1.1 sensory excitation and 0.16 sensory
threshold. The direct baseline feeds each positive-excess sensory spike
straight into its matching payout filter at the same gain and decay.
The shared controller remains unchanged. The trained network shares five
parameters across six local E–I units.

At each optimization step the physical trajectory and pre-reset normalized
voltages z = V/threshold − 1 are recorded using binary spikes. For local
derivative probes the spike output is H(z0) + g(z0)(z − z0), with
g(z0) = 0.5/(1 + 4|z0|)^2. Reset and refractory masks are held fixed.
Centered differences of these anchored surrogate rollouts give the gradient
in scaled parameter coordinates, through recurrent activity, tendon
actuation, contacts and delayed gauge feedback. The probe step is 1e−5.
This is a surrogate derivative, not an exact derivative of discontinuous
spikes. Contact switches can also make it noisy. sg_check.py checks the
unperturbed surrogate and prints a half-step sensitivity comparison.

Three Adam runs of 60 updates each evaluated 183 hard checkpoints, including
the three initial states. A preliminary single-start experiment motivated
the extra starts. Its test seeds are excluded from the reported tests.
All seeds below are offsets from 29134. Training cycles offsets 2000–2015.
Selection uses 3000–3003, with both paths equally weighted. Main evaluation
uses 4000–4031. Only noise changes, so generalization to other layouts
or motions has not been established.

Start 0, update 27 minimized validation loss (0.8104 versus 0.8253 for
fixed local). Parameters were 6.421 mm, 0.2151 s, 0 inhibition, 1.164
excitation and 0.1287 threshold. Bypassing the trained E–I layer with the
same tuned sensor and readout yielded identical recorded main-test metrics.
Training did not demonstrate a need for lateral inhibition.

| Mean test loss, lower is better | Shared | Local | Six | Trained |
|---|---:|---:|---:|---:|
| Main | 0.7760 | 0.8086 | 0.8086 | 0.8229 |
| Replication | 0.7759 | 0.7995 | 0.7995 | 0.8164 |

## Additional motion-constrained selection

After the main analysis, we selected the lowest validation loss with
strictly lower mean total travel and RMS than fixed local on each path.
Start 1, update 34 qualified. We evaluated it on fresh offsets 5000–5031.
The following medians compare fixed local to this additional checkpoint.

| Path | Travel mm | RMS mm | Peak N | Impulse N s |
|---|---|---|---|---|
| Figure eight | 334.05 → 298.32 | 14.32 → 11.20 | 0.598 → 0.796 | 0.806 → 1.187 |
| Asymmetric loop | 302.47 → 268.36 | 14.93 → 12.08 | 0.734 → 1.132 | 0.846 → 1.260 |

The constrained checkpoint had a mean replication loss of 0.8346. It
improved motion metrics by yielding less and accepting higher loads.

## Reproduce

From deployment_loihi, with NumPy and the video dependencies in PRESENTATION.md:

```sh
mkdir -p build
c++ -O3 -std=c++17 -shared -fPIC paths.cpp -o build/paths.so
c++ -DPRESENTATION_LIGHT -O3 -std=c++17 -shared -fPIC ../../../numeric-rigidlink/research/reactive-compliance/render.cpp -o build/render.so
.venv/bin/python verify_local.py
.venv/bin/python surrogate.py
.venv/bin/python sg_check.py
/usr/bin/python3 present.py --sg
```
