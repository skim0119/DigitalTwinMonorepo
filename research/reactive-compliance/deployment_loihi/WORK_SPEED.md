# Does yielding save mechanical work or increase sweep speed?

[Comparison figure](work_speed.pdf) · [Operating limits](work_limits.csv) ·
[Per-speed summaries](work_summary.csv) · [Raw trials](work_trials.csv) ·
[Step checks](work_checks.csv) · [Fresh seeds](work_confirm.csv)

**The shared E–I reflex gave the strongest combination of low work and
force-limited throughput in this simulation.** The improvement depended on
the allowed contact load, spatial accuracy and tendon rate. The benchmark
does not establish a maximum physical speed, electrical energy saving
or a biological contact limit.

![Mechanical work and fastest qualifying speeds](work_speed.png)

## Work at matched speed

Six spheres, six seconds per sweep. The table reports medians across 16
gauge-noise trials per controller or one deterministic passive run. Each
trial averages two consecutive sweeps. Work includes the complete motor
command. The negative column is the magnitude of work returned to the drive.
All trials are included here, even those that would fail a force or rate
constraint. The figure's upper dashed line marks this speed.

| Path | Reflex | Positive mJ | Negative magnitude mJ | Net mJ | Travel mm | Worst-cycle RMS mm |
|---|---|---:|---:|---:|---:|---:|
| Figure eight | Passive | 633.8 | 575.7 | 58.1 | 302.4 | 10.3 |
| | Shared E–I | 501.2 | 456.1 | 45.1 | 293.9 | 12.3 |
| | Local E–I | 553.9 | 501.3 | 52.6 | 334.2 | 14.7 |
| | Six sensory | 553.9 | 501.3 | 52.6 | 334.2 | 14.7 |
| | Trained local | 555.3 | 500.5 | 54.4 | 340.1 | 15.1 |
| Asymmetric loop | Passive | 572.9 | 508.3 | 64.6 | 270.3 | 11.9 |
| | Shared E–I | 475.9 | 431.5 | 44.5 | 264.9 | 12.4 |
| | Local E–I | 501.5 | 449.4 | 52.1 | 303.1 | 15.0 |
| | Six sensory | 501.5 | 449.4 | 52.1 | 303.1 | 15.0 |
| | Trained local | 505.8 | 449.9 | 54.0 | 310.8 | 15.5 |

Medians are computed separately. Shared positive work fell by 20.9% and
16.9% relative to passive. Even local feedback saved 12.6% and 12.5%
despite greater travel. More motion under light tension can cost less work.
At 12 s, local positive work exceeded passive on both paths (692 vs 620 mJ
and 610 vs 561 mJ). Work per sweep and power are distinct. Shared figure-eight
positive power rose from 84 mW at 6 s to 186 mW at 2.5 s.

Positive input is the sum over tendons and substeps of max(0, Tbar times
change in shortening). Negative work uses the opposite sign before taking
the positive part. Tension is twice positive extension in N for mm. Tbar
integrates tension along the line between consecutive signed extensions,
including the point where a cable becomes slack. This avoids charging for
slack travel or canceling opposing motors. One N mm equals one mJ.
No regeneration, motor holding current, transmission efficiency, electrical
consumption or neural compute cost is inferred. Net work can also include
a change in stored energy between endpoints.

## Speed with task constraints

We chose an illustrative 0.8 N cap on the peak sum of normal force
magnitudes, a 50 mm/s per-tendon command-rate cap and a 40 mm waypoint
tolerance. These are exploratory analysis thresholds, selected to show
the tradeoff. They are not measured hardware ratings. A rate violation
disqualifies the run. The simulator does not clip or slow that command.

The target is the free 6 s tip trajectory at matched phase. Each cycle
must reach all 12 reference midpoints in order, each within its own
one-twelfth time window, with 3D RMS error at most 20 mm, final phase
error at most 15 mm and no remaining load at the last bin. The maximum
load and rate over both cycles must pass. Each speed needs at least 15 of
16 paired noise trials passing all tests (one run for passive). Numbers
are fastest *tested* periods in seconds, not fitted boundaries. Blank CSV
entries or dashes mean no qualifying speed in 1–12 s. Passing one speed
does not imply every slower one passes.

| Layout and path | Load cap | Passive | Shared | Local | Six | Trained |
|---|---:|---:|---:|---:|---:|---:|
| Six, figure eight | 0.8 N | 7 | 2.5 | 6.5 | 6.5 | 7 |
| Six, figure eight | 0.9 N | 2.5 | 2.5 | 6.5 | 6.5 | 7 |
| Six, loop | 0.8 N | — | 6 | — | — | — |
| Six, loop | 0.9 N | — | 3 | — | — | — |
| Two, figure eight | 0.8 N | 2.5 | 2.5 | 5.5 | 5.5 | 11 |
| Two, loop | 0.8 N | — | 2.75 | 5.5 | 5.5 | 9 |

The six-sphere figure-eight speed ratio at 0.8 N was 2.8 on the main grid
and about 2.6 with refined mechanics. At 0.9 N the shared and passive
controllers tied. In the two-sphere figure eight they also tied at 0.8 N.
On the six-sphere loop, tightening the waypoint tolerance from 40 to 35 mm
eliminated every qualifying result at 0.8 N. Relaxing it to 45 mm allowed
local and six-cell controllers to complete in 5.5 s. Removing the rate cap
gave the local controller a 2.5 s qualifying figure eight at 0.8 N.
The speed advantage therefore depends on what constitutes a useful sweep.

## Protocol and numerical checks

The [same six spheres](FIELD.md) and the A–B subset were held fixed. We
resampled the 400 Hz decoded output of a warmed-up LIF ring, changing
only the playback period. This isolates motion rate from neural readout
filtering and is not a demonstration of variable-speed autonomous CPGs.
Tension calibration is recomputed at each rate using the free arm.
The reference for scoring stays fixed. Reflex sampling stays at 100 Hz
with a 20 ms delay, 0.04 N independent Gaussian noise per gauge and seeds
39134–39149. We reused the [original controllers](SURROGATE.md) and the
minimum-validation-loss checkpoint without retuning. No hardware was used.

To avoid instantaneous motor steps we linearly interpolate commands across
10 ms, using midpoint commands for the 2.5 ms mechanical steps. Tensions
and positions are sampled at bin end. A free warm-up is followed by two
loaded cycles without state resets. Integration includes the transition
from the warm-up and the cycle boundary. This changes the single-cycle,
held-command protocol, so peak numbers can differ from earlier studies.
The model is overdamped and excludes inertia and motor bandwidth. Fast
points are numerical stress tests.

The 24 periods on two paths and two layouts give 6,240 loaded trials plus
48 free references. Each group uses one passive run and 16 each for the
four reflexes. Local and direct results overlap at 6 s but can separate
at other speeds. Halving the step to 1.25 ms changed six-second median
positive work by less than 0.7% across both paths and all five conditions.
Clear controls produced no corrective payout in the checked subset.

At 1.25 ms with fresh seeds 39234–39297, shared passed 64/64 at 2.5 s
on the figure eight and 61/64 at 6 s on the loop. The 5.5 s loop passed
43/64. Passive figure-eight peak at 6.5 s shifted from 0.80052 N at 2.5 ms
to 0.79999 N at 1.25 ms and 0.79960 N at 0.3125 ms. This marginal case
motivates reporting a range. Only sensor noise and numerical resolution
were varied for these checks. No confidence about new layouts follows.

## Reproduce from deployment_loihi

Requires NumPy and the existing paths module, plus Matplotlib and Times
New Roman for plotting. CSV seed values are offsets from 39134.

```sh
mkdir -p build
c++ -O3 -std=c++17 -shared -fPIC paths.cpp -o build/paths.so
c++ -O3 -std=c++17 -shared -fPIC work_speed.cpp -o build/work_speed.so
.venv/bin/python work_speed.py
.venv/bin/python check_work.py
.venv/bin/python confirm_work.py
MPLCONFIGDIR=$PWD/build/mpl /usr/bin/python3 work_report.py
```

## Randomized follow-up

[Random obstacle fields](RANDOM_FIELDS.md) compares the same five frozen controllers across 48 new layouts and includes a synchronized animation and fresh-noise checks.
