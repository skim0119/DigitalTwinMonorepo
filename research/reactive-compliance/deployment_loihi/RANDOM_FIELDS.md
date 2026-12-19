# Does a tendon reflex buy speed in unfamiliar obstacle fields?

[Watch the 58 s animation](random.mp4) · [Figure PDF](random_comparison.pdf) · [Original fixed layouts](WORK_SPEED.md)

**Shared E–I reduced mechanical work and peak force, with no consistent throughput gain over passive motion.** At six seconds per sweep it saved 24.8% of positive work across all random attempts. The saving was **3.8%** on the 14 cases where both passed. On these matched successes, mean peak force fell from 0.430 to 0.379 N and mean worst-cycle RMS error rose from 3.39 to 3.73 mm. Counting failed attempts as equally useful sweeps would overstate the benefit.

![Work, attainable speed and sensitivity to contact load](random_comparison.png)

Each case is one layout on one of two paths. Bars average both paths within each count group. Lines average all counts and vary only the peak force limit. The dotted line marks 0.8 N. The local E–I and six-sensor curves overlap at this resolution.

## Random placement

36 layouts, 72 cases. The first five numeric columns summarize the same six-second command including failures. Work is per sweep. Each cell gives the mean across cases after taking the median over noise within each case. Negative work is reported as a magnitude. The last two columns search the full speed grid.

| Controller | Positive mJ | Negative mJ | Net mJ | Peak N | Pass at 6 s | Any speed | Sweeps/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Passive | 615.7 | 535.9 | 79.9 | 3.37 | 14 | 14 | 4.61 |
| Shared E–I | 463.0 | 407.8 | 55.2 | 2.09 | 15 | 15 | 4.45 |
| Local E–I | 539.6 | 474.8 | 64.9 | 2.40 | 7 | 15 | 3.94 |
| Six sensory | 539.5 | 474.7 | 64.9 | 2.40 | 7 | 15 | 3.94 |
| Trained local | 541.4 | 474.9 | 66.2 | 2.39 | 6 | 15 | 3.35 |

- **Success matters.** All five passed at 6 s in just six cases. Their mean positive work on those cases was 618.2, 605.8, 605.8, 605.8 and 606.5 mJ in table order. The passive–shared comparison on 14 jointly successful cases was 600.1 versus 577.5 mJ. Over all attempts, shared reduced work by 152.7 mJ while increasing mean worst-cycle RMS error from 21.84 to 24.69 mm.
- **Coverage and speed differ.** No controller qualified on 57 cases, including all 48 cases with five or more spheres. The other 15 included one extra success for each active controller, the two-sphere loop in layout 8. Shared beat passive twice, tied 64 times and lost six times. On the 14 cases with a qualifying speed for both, passive averaged 23.70 sweeps/min versus 22.17 for shared.
- **Path effects.** Mean throughput for passive, shared, local, six sensory and trained was 5.22, 4.97, 4.37, 4.37 and 3.89 on the figure eight and 4.00, 3.93, 3.51, 3.51 and 2.81 on the loop. At one common 6 s period, counting failures as zero, passive and shared delivered 1.94 and 2.08 sweeps/min across all cases.
- **Uncertainty.** The paired shared-minus-passive difference in mean fastest throughput was −0.16 sweeps/min (95% bootstrap interval −0.59 to +0.30). The corresponding all-attempt work interval was −162.7 to −142.6 mJ. These descriptive intervals resample three layouts within each sphere count 10,000 times, keeping both paths and all controllers together. Only three independent layouts per count limit precision.
- **Sensitivity.** At 0.6 N, passive and shared achieved 3.36 and 3.56 sweeps/min. At 1.5 N they achieved 7.26 and 7.80. Removing only the tendon-rate criterion at 0.8 N gave 8.08 and 8.81. The ranking depends on the operating limits.

## Shallow contacts

After seeing the many failures above, we generated **12 additional layouts**, one per count, with a geometric limit on intrusion into free motion. We report them separately. Each row covers 24 cases.

| Controller | Positive mJ | Net mJ | Peak N | RMS mm | Pass at 6 s | Any speed | Sweeps/min |
|---|---:|---:|---:|---:|---:|---:|---:|
| Passive | 593.6 | 41.8 | 0.303 | 1.81 | 24 | 24 | 25.06 |
| Shared E–I | 582.4 | 40.7 | 0.283 | 1.99 | 24 | 24 | 24.94 |
| Local E–I | 569.6 | 42.1 | 0.295 | 4.87 | 13 | 24 | 12.24 |
| Six sensory | 569.6 | 42.1 | 0.295 | 4.87 | 13 | 24 | 12.24 |
| Trained local | 567.5 | 42.9 | 0.293 | 5.52 | 6 | 24 | 9.50 |

Shared saved 1.9% in positive work and tied passive for speed in 23 cases. All controllers passed the force criterion at 6 s on all cases. Only 13 local, 13 six-sensory and six trained cases passed the tendon-rate criterion. Removing just this criterion increased six-second successes to 24, 24 and 23. Abrupt corrections can meet the load limit while demanding fast tendon motion. Local E–I gave no measurable throughput advantage over six sensory cells here.

The successful dense shallow fields show why the number of spheres alone is a poor difficulty measure. This follow-up also changed the radial sampling range and the sampled layouts. It cannot isolate a causal effect of intrusion depth.

## Checks with fresh noise

We fixed the fastest qualifying period for each case and repeated each active selection with 32 new noise sequences, requiring at least 29 successes. Passive was rerun once. A failed confirmation scores zero without looking for another period. A slower speed may still work.

| Controller | Random confirmed / 72 | Sweeps/min | Shallow confirmed / 24 | Sweeps/min |
|---|---:|---:|---:|---:|
| Passive | 14 | 4.61 | 24 | 25.06 |
| Shared E–I | 14 | 4.15 | 24 | 24.94 |
| Local E–I | 13 | 3.40 | 22 | 11.38 |
| Six sensory | 13 | 3.40 | 22 | 11.38 |
| Trained local | 12 | 2.70 | 19 | 7.61 |

The extra shared success in layout 8 held up. Its lost case was layout 20 on the loop at 2.75 s, with 28/32 passes. This tests noise sensitivity on the same geometries.

## Protocol

- Simulated rigid-link arm with a fixed mount, linear elasticity and six tip tendons. We retained the five parameter sets, including the previously selected surrogate-trained checkpoint. No tuning or retraining. No hardware. The 120-cell spiking movement generator produced the same decoded trajectory for every controller on a given path. We time-scaled that trajectory across 24 periods from 1 to 12 s. Feedback stayed at 100 Hz with a two-bin delay, 0.04 N Gaussian gauge noise and a speed-specific free tension reference. Mechanics used 2.5 ms steps. The overdamped model does not predict physical top speed or motor dynamics.
- Sampled three permutations' worth of counts from 1 through 12 in shuffled order. Proposed sphere radii uniformly from 7–18 mm, center depth from 130–245 mm below the mount, uniform azimuth and uniform area in a depth-dependent annulus. Its inner radius was 14 mm. The outer radius was 12 mm beyond an interpolated reach of 15, 25, 43, 71 and 86 mm at depths of 130, 165, 200, 225 and 245 mm. Required at least 2 mm separation and 1 mm clearance from the warmed arm at the start of every path and speed. No selection on contact, work, force or success. One passive case had no contact at 6 s.
- Shallow placements used a 30 mm outer margin and required each sphere to overlap the union of the two free 6 s swept arm volumes by 1–6 mm at its deepest point. This geometric proxy samples every 40 ms and uses the larger endpoint radius along each segment. Actual contact depends on the path, speed and arm deformation.
- Layout seeds were 20261213 and 20261214. Both paths shared each field. At each speed we ran one deterministic passive trial and 16 per active controller with matched noise seeds 89134 + 16 × layout ID + replicate (zero-based). Confirmation seeds start at 139134 + 32 × ID. The grid contains 149,760 trials, each with one free warm-up and two scored cycles.
- Positive work sums the positive part of mean tension times motor shortening over every tendon and substep, divided by two cycles. Mean tension integrates the taut part of the linearly varying extension at 2 N/mm. One N mm equals one mJ. This measures mechanical input, excluding holding current, drive losses, regeneration and neural computation.
- A qualifying trial requires peak summed normal contact force ≤0.8 N and peak per-tendon command rate ≤50 mm/s across both cycles. Each cycle must visit all 12 ordered midpoint targets within its respective time windows and 40 mm tolerance, maintain 3D RMS ≤20 mm and endpoint error ≤15 mm against the phase-matched free 6 s trajectory, and unload at the end (<10⁻⁸ N). The exploratory limits are scoring criteria. Motor commands are not clipped.
- At each speed we require 15/16 active passes or one passive pass. Throughput averages 60 divided by the fastest qualifying period per case, assigning zero if none qualifies. This estimates the tested envelope with case-specific speed selection. It does not imply the controller can choose that speed online. Slower speeds can fail too.

## Animation and data

The film shows layout 20 on the figure eight at 3 s, then loop layouts 8, 19 and 45 at 6 s. They illustrate a fast sweep, a marginal pass, a blocked path and a shallow field. The displayed trial uses replicate zero. Work accumulates over both cycles. The top raster shows source movement spikes by phase, and the lower rasters show sensory spikes by channel in simulation time. The force scale is shared within each scene. End cards use all original trials before confirmation. Recorded poses and metrics were checked against the scored runs.

| Data | Layouts | Per speed | Fastest | Fresh noise | Trial metrics |
|---|---|---|---|---|---|
| Random | [CSV](random_layouts.csv) | [CSV](random_summary.csv) | [CSV](random_limits.csv) | [CSV](random_confirm.csv) | [NPZ](random_trials.npz) |
| Shallow | [CSV](grazing_layouts.csv) | [CSV](grazing_summary.csv) | [CSV](grazing_limits.csv) | [CSV](grazing_confirm.csv) | [NPZ](grazing_trials.npz) |

Coordinates are in mm. Per-speed CSVs report medians and pass counts. The required force cap is infinite if too few runs meet the other constraints. NPZ axes are layout, path, period, trial and metric with labels stored alongside. Trial order is one passive run then 16 replicates for each active model in table order.

## Reproduce from deployment_loihi

Use the existing NumPy environment for simulation and the plotting environment with Matplotlib, Pillow, Times New Roman and FFmpeg for figures and video.

```sh
mkdir -p build
c++ -O3 -std=c++17 -shared -fPIC paths.cpp -o build/paths.so
c++ -O3 -std=c++17 -shared -fPIC work_speed.cpp -o build/work_speed.so
c++ -DPRESENTATION_LIGHT -O3 -std=c++17 -shared -fPIC ../../../numeric-rigidlink/research/reactive-compliance/render.cpp -o build/render.so
.venv/bin/python random_field.py
.venv/bin/python random_field.py --grazing
.venv/bin/python random_report.py
.venv/bin/python random_report.py --grazing
.venv/bin/python random_confirm.py
.venv/bin/python random_video_data.py
MPLCONFIGDIR=$PWD/build/mpl /usr/bin/python3 random_plot.py
/usr/bin/python3 random_movie.py
```
