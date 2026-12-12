# How Much Feedback Does a Tendon-Driven Soft Arm Need to Yield?

[Six-page paper](paper.pdf) · [LaTeX source](paper-source.zip) · [Before and after video](demo.mp4) · [Research log](PROGRESS.md) · [Hardware protocol](HARDWARE.md)

A numerical SpiRob sweeps past an unexpected sphere. A 120-cell spiking central pattern generator (CPG) or the two-unit rate baseline supplies six tendon readouts for one turn every six seconds. A phase-dependent tension residual selects a group of tendons to release. The arm has no obstacle sensor or online planner. The reduced plant uses [the measured arm geometry](../../assets/taper_arm_geometry_joint.csv) and linear joint elasticity with finite rotations, unilateral cable forces and contact. No code in this study talks to hardware.

The passive arm completed every nominal trial. The effect to explain is **lower contact load during continued motion**. In the 1,024-placement test, the 32-cell network, four independent signed cells and a one-pole filter reduced median paired peak force by 13.28%, 13.06% and 12.99%. The filter responded earlier and used less positive spool work, but moved on every clear sweep at five times the nominal independent sensor noise. In a new 256-case follow-up, a thresholded filter rejected those disturbances and responded later. Temporal correlation produced frequent false responses across all methods. An energy or execution-speed advantage for Loihi remains an experimental question.

The [animation](demo.mp4) uses the same solver, gauge draws and obstacle in both panels. The first 0.72 s is an illustration of free motion using the end of the free orbit. The scored turn begins at insertion. The raster displays every spike. Each circuit lamp remains lit for 50 ms of simulation time. The cursor follows 10 ms solver records, using the bin maximum for load and the final substep's sampled pose. The view slows to one frame per controller tick during the burst. The final card distinguishes these illustrative examples from the test distribution.

| Video start | Encounter |
| --- | --- |
| 0.00 s | 90% station, centered 14 mm sphere |
| 10.88 s | 60% station, same radius |
| 23.88 s | 91.1% station, 7.74 mm sphere offset inward |
| 34.76 s | Test medians and response definition |

## Neural rhythm and contact feedback

The baseline for Tables I–III uses two signed linear rate states. The recurrent weights are the cosine and signed sine of one mechanical phase increment. Only initialization and weight construction need trigonometry for the rhythm. The six fixed output directions are 60 degrees apart. The oscillator runs from warm-up through insertion and contact. Its delayed state drives both tension projections. The reference template stays indexed by the synchronized sample counter. The gated spiking circuit modifies tendon lengths downstream without resetting the rhythm. The combined loop still includes nonlinear thresholds, clipping, slack and contact.

The optional writable float64 rhythm array in study.sim and experiments.episode has shape (ticks, 8). Rows store the two rate states and six normalized readouts at the gauge sampling instant. Figure 2 shows rate readouts and reflex spikes. Figure 5 and the animation use the LIF ring and show the full-cycle CPG and reflex rasters. The passive condition means CPG alone. The analytic sinusoid is retained for verification with recurrent=False. Run verify_cpg.py to compare the two drives in free space and on the held-out contact ensemble.

## Reproduce locally

From this directory, set `PYTHON` on the make command line if the repository virtual environment is absent. The recorded run used Python 3.11.14, NumPy 2.4.6, Matplotlib 3.11.2 and Apple clang 21. C++17, a Unix shared-library toolchain, TeX Live with latexmk, newtx and IEEE conference fonts, Poppler, and FFmpeg with libx264 cover the full build. Plotting requires Times New Roman, both regular and bold, discoverable by Matplotlib. A missing font stops figure generation to prevent silent substitution. No GPU is needed. Run Make serially.

```sh
make check                   # Native library, independent checks and summaries
make paper                   # Refresh figures from stored cases, typeset six pages
make movie                   # Regenerate the side-by-side numerical video
make package                 # Assemble the standalone LaTeX source ZIP
make reproduce               # Replace all CSVs by rerunning the entire experiment
```

`make check` writes `build/estimates.txt`, `build/comparisons.txt`, `build/host_trace.csv` and `build/integer_trace.csv`. `make reproduce` also runs the checks, typesetting, packaging and movie generation. The numerical and plotting code only needs NumPy and Matplotlib in Python. The TeX-only package can be built with `latexmk -pdf main.tex` in a clean directory containing the two TeX files, ieeeconf.cls and figures/. The class is the same one used for the previous local manuscript and retains its original licensing header.

## Evidence and code

| File | What to inspect |
| --- | --- |
| arm.cpp | Kinematics, tapered contact, force balance, measurement delay and event logic |
| study.py | Native interface, sensor samples and task scores |
| experiments.py | Placement seeds, exclusion rule, paired noise, mechanical and control baselines |
| coupling.py | Offline gradient diagnostic on passive shapes at peak and first event |
| verify.py | Independent reference recurrence, matched soft transmission, gradient and outcome checks |
| analysis.py | Paired estimates and 10,000-placement-bootstrap intervals |
| figures.py, movie.py and render.cpp | Vector figures and animation made from solver states |
| results/paired.csv | Sample A, 512 accepted geometries, noiseless calibration |
| results/confirm.csv | Sample B, 512 new geometries for the filtered output |
| results/guard.csv | Sample C, 1,024 new geometries for the sign gate and comparison controllers |
| results/grid.csv | 1,186 valid placements out of 1,701 cells, three radial offsets |
| results/diagnostic.csv | Local force-to-residual transfer at passive states in A |
| results/stress.csv and clear.csv | Exploratory A parameter sweeps and clear controls |
| results/transfer.csv and blank.csv | C stress tests and no-obstacle controls |

Match by sample, stress and id, never by row number alone. The proposal index is zero-based, with offsets 10000 for B and 20000 for C. Noise uses seed 29134 + id. The grid uses a separate enumeration. Clear runs inherit case labels but remove the sphere. `lif` means the advanced projection alone. `guard` is the original gated LIF. `guardSmooth` applies the two-stage output filter. `rate` uses continuous drive. Its nonzero updates are not spikes. `soft` is matched to nominal free motion only. The grid and demonstrations use the A calibration convention. Columns are stored to 12 significant digits. Small numerical differences can change threshold crossings across platforms.

The simulator returns one row per 10 ms. Columns 0–5 are cable tensions, 6–68 the 21 centerline nodes flattened in xyz order, 69 the active candidate span, 70–71 the transverse normal, 72 the minimum signed gap over the tick, 73–74 peak and integrated normal force, 75 signed payout, 76 input residual, 77 signed event or rate drive, 78 peak tendon tension and 79 integer charge. Positions and payouts use mm, force N and time s. A missing sphere uses a large positive gap sentinel. Samples of pose and tension come from the start of the last mechanical substep.

In CSVs, s denotes the station fraction, R the sphere radius, f the signed offset fraction and phase the azimuth in radians. Peak and impulse refer to normal contact. RMS and end denote 3-D tracking RMS and maximum final-half-second error. Speed is peak sampled tip speed, tv is total variation of velocity, lag is maximum angular lag in radians and rmin is minimum projected radius. Active counts nonzero event or rate inputs, update counts payout changes above 0.001 mm, and slack is the fraction of channel samples at zero tension. Onset and first are zero-based contact and event tick indices with −1 indicating absence.

## Submission status

The PDF is anonymous and includes an AI-use acknowledgment. [IEEE RAS lists March 1, 2027 for IROS submissions](https://www.ieee-ras.org/event/2027-ieee-rsj-international-conference-on-intelligent-robots-and-systems-iros-70525/). [RoboSoft 2027](https://robosoft27.com/call-for-papers/) has closed contributed papers. The specific IROS 2027 template, review anonymity, page allowance and submission PDF checks must be reconfirmed from the final author kit. Confirm authorship, affiliations, funding, data release and the [IEEE AI disclosure](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/) with the human authors. This is an unsubmitted numerical manuscript. No chip benchmarking or physical validation has been performed.

## Neural circuit extension

Run `make build/arm.so` then `../../../.venv/bin/python neural.py` for the additional 1,024 paired draws (seed 72061, id offset 30000). Each draw includes passive drive, the gated single cell, full E–I and five ablations. The additional run is included in `make reproduce`. See [network.h](network.h), [trial scores](results/neural.csv) and [Figure 2](figures/response.pdf).

In the population rows use E + I for total spikes. The inherited spikes field is the sum of absolute net decoder inputs, and active counts ticks with nonzero net input. Column 77 of a solver trace holds that signed fractional decoder input. A writable NumPy float64 trace of shape (600,64) passed to episode records 32 binary emissions followed by 32 pre-reset potentials on each tick. Channel order is E+ (12), E− (12), I+ (4), I− (4). A buffer is reused on the next episode, so copy it to retain a trace. Figure 2 replays the two examples directly. The neural simulator is floating point and has not been ported to Loihi.

## Comparing controllers with the same information

The short names below match the CSV records. Each controller uses the same calibration and gauge stream, 100 Hz sampling and measurement age, projection, sign gate, deadband and scalar payout bounds. Feedback alters future gauge readings. The paired comparison shares exogenous noise draws and does not impose identical post-contact tensions.

| Method | Controller |
| --- | --- |
| passive | Sinusoidal lengths with no feedback |
| guard, single | Original signed LIF at gain 1.2, then the same cell with gain calibrated on development trials |
| ei | Two opposing 12-cell excitatory pools, each recruiting four inhibitory cells |
| direct | Proportional payout with a limited follower |
| rc | One leaky accumulator and the follower |
| relay | Schmitt relay with on and off thresholds of 0.15 and 0.075 N after the common deadband |
| ladder | Signed fraction of 12 static comparators exceeding their sustained-input thresholds |
| four | Four independent signed LIF states with staggered thresholds |
| filtered | A leaky input stage and a second threshold before the RC accumulator, added after the clear trials |
| fixed | C99 integer projection, gate, four cells, decoder and follower, with host-supplied phase weights |

[compare.py](compare.py) runs the gain and noise studies with the alternatives in [circuits.h](circuits.h). [fixed_reflex.h](fixed_reflex.h) is self-contained. [competition.py](competition.py) replays full and disconnected circuits with matched disturbances. [verify_matched.py](verify_matched.py) independently checks all six command jumps at every step of a test trajectory and replays the integer policy. [check_tables.py](check_tables.py) checks all 145 numeric entries in the manuscript tables against the paired records at the displayed precision.

| Data | Design |
| --- | --- |
| [calibration.csv](results/calibration.csv), [fitted.csv](results/fitted.csv) | Seed 61031, proposal offset 40000. Each of 128 accepted placements is run at 13 gains per alternative, then at the chosen gain. The latter file includes the later thresholded filter. |
| [matched.csv](results/matched.csv) | Seed 61033, offset 60000. All 1,024 accepted placements. Frozen gains target median relative relief on development cases. The direct controller could not reach the target. |
| [challenge.csv](results/challenge.csv) | First 128 test placements with changed friction, delay, noise, stiffness, integration step, period, motor slew and bias, plus clear turns. A changed free circle can invalidate a placement. |
| [noise.csv](results/noise.csv) | Seed 61034, offset 70000. The 256 follow-up placements use the same underlying standard-normal draws across noise conditions. The correlated condition preserves marginal variance. |
| [competition.csv](results/competition.csv) | Replay of the 1,024 ablation placements and high-noise contact and clear follow-ups. Overlap counts ticks where a previous inhibitory volley reaches an opposing E cell with positive pre-reset voltage in the disconnected circuit. |

The gain search uses the first rising crossing of the network's development relief, with interpolation in log gain. An earlier nearest-match rule was discarded after an exploratory run on different placements. Matching one endpoint cannot match all controller trade-offs. The separate follow-up reports the later designs on new data. The study tests one simulated arm, without randomizing model parameters across specimens.

The additional timing columns are in ms from insertion. **contact** and **passive_peak** use the start of the corresponding mechanical substep in the passive run. **small**, **action** and **large** are the first ticks with absolute signed payout of at least 0.05, 0.10 and 0.20 mm. A missing crossing is −1. Delay is action minus contact when both occur in that order. Counts before the peak require a strictly earlier bin than the passive maximum. **cells** counts individual events, including all interneurons, with −1 for nonspiking methods. **work** sums positive increments of tendon spring energy at frozen pose during each spool command change in mJ. **dose** is the time integral of summed squared tensions in N² s. Neither field measures electronics or supply energy.

## Spiking CPG

[Full-cycle raster](figures/cycle.pdf) · [Ring](spiking.h) · [Paired experiment](spiking.py) · [Test data](results/spiking.csv) · [Fresh placements](results/spike_holdout.csv)

Use `episode(case, methods=["passive","ei"], spiking=True, events=ring, trace=tr)` with a writable uint8 ring buffer of shape (2400, 120) and a float64 reflex buffer of shape (600, 64). Copy each buffer before advancing to the next controller. The movie uses this setting. The rhythm comes from a single propagating impulse and has no external phase drive. Fixed weights computed at initialization compensate for the response of the synaptic filters at the target frequency. Only spike events feed the filters. The six-second design uses 400 Hz and four readout stages. Set poles=3 for the ablation. Other periods require a redesign of the propagation delay and readout weights. The reference experiments retain the rate drive by default.

After make build/arm.so, run spiking.py to reproduce both ensembles. They use identical world coordinates and sensor noise across drives, with each drive calibrated in free space. Tracking errors compare with the original rate trajectory. Relief and response timing use each drive's own passive trial. The stress column identifies rate, three (three filters) and lif (four filters). Free TV is velocity variation on a clear sweep in mm/s. The cells column counts reflex events and ring counts CPG spikes. Figure 5 replaces the two failure examples in the six-page paper. Their [original plot](figures/failure.pdf) remains available.
