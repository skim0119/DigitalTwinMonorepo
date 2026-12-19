# How Much Feedback Does a Tendon-Driven Soft Arm Need to Yield?

Start at the [project guide](../../../research/reactive-compliance/README.md). The [deployment study](../../../research/reactive-compliance/deployment_loihi/README.md) shares this plant. The [manuscript](../../../manuscript/reactive-compliance/README.md) uses [local evidence](../../../data/reactive-compliance/README.md). Run numerical commands from this directory.

[Six-page paper](paper.pdf) · [Four-page supplement](supplement.pdf) · [LaTeX source](paper-source.zip) · [Before and after video](demo.mp4) · [Research log](PROGRESS.md) · [Hardware protocol](HARDWARE.md)

**Randomized study** · [Animation](../../../deployment_loihi/random.mp4) · [Field results and reproduction](../../../deployment_loihi/RANDOM_FIELDS.md) · [Mechanical work](../../../deployment_loihi/WORK_SPEED.md) · [Tendon-local comparison](../../../deployment_loihi/LOCAL.md) · [Surrogate training](../../../deployment_loihi/SURROGATE.md) · [Loihi 1 sensory substitution](../../../deployment_loihi/QUANT.md)

**Which controller is which?** Smooth E–I is the 32-cell directional controller in the original circle benchmark. Shared E–I adds the six fast sensory cells and is the reference for the noncircular and speed experiments. Local E–I has a separate excitatory and inhibitory cell per tendon. The direct six-cell control omits those interneurons. Trained local uses the minimum-validation-loss checkpoint. Only the separate sensory substitution tests used the chip. All mechanics are simulated.

At six seconds per sweep, shared E–I saved 24.8% in mean positive mechanical work over all 72 random cases and 3.8% where both it and passive control passed. The speed envelope showed no consistent shared advantage. The 24 shallow-contact cases are a separate follow-up. The paper's new Figure 4 and Table II use the same recorded two-cycle trials. The supplement preserves the full motor, noise and shape comparisons and adds timing, hardware, training and confirmation details.

**Fast sensory extension** · [Results and protocol](SENSORY.md) · [Membrane potential animation](sensory.mp4) · [Comparison figure](figures/sensory.pdf)

The original circular controller is **smooth E–I**. A 120-cell spiking central pattern generator drives a six-second sweep. Six tendon gauges and a phase-indexed free template supply a 32-cell reflex with no obstacle coordinates or load measurements. Each 100 Hz reflex update changes a target. Two serial 50 ms motor filters evolve at 400 Hz with a 60 mm/s signed slew bound. The new deadband, gain and target decay are 0.04 N, 1.8 mm and 380 ms. [Primary settings and experiments](primary.py) define this configuration once. The earlier held controller is the explicit original comparator.

The [main comparison](results/motor_test.csv) contains 1,024 placements. Smooth E–I reduced median paired peak load 16.52% from passive drive and force-rate variation 89.98% from original E–I. It added 0.263 mm median paired tracking error relative to original E–I. The [ablations](results/motor_ablation.csv) attribute most smoothing to the follower. A simple RC controller gave 17.03% peak relief with the same motor dynamics. Smooth E–I triggered in 212 of 256 [clear turns at 0.20 N gauge noise](results/motor_noise.csv), compared with none for the single LIF. Nominal gauge noise was 0.04 N. This circle benchmark used simulated neurons.

### Animation

The arms share the spiking drive, gauge noise and obstacle. The right arm always uses smooth E–I. The movie runs at half speed with one 10 ms tick per frame, including a half-second free lead-in and a held final frame. The load and payout curves use every 2.5 ms sample. The live force labels use the maximum in the current tick. Raster and circuit lamps show the right arm with 50 ms persistence for the lamps.

| Video start | Obstacle | Left arm |
| --- | --- | --- |
| 0.00 s | 90% station, 14 mm sphere | Original E–I |
| 14.30 s | 60% station, 14 mm sphere | Passive |
| 28.60 s | 91.1% station, inward-offset sphere | Original E–I |
| 42.90 s | Five-lobed star | Passive |
| 57.20 s | Crescent | Passive |
| 71.50 s | Twisted S | Passive |
| 85.80 s | Matched outcomes on 128 placements per shape | |

The [compound tests](results/shapes.csv) use the same 128 placements for each obstacle including the reference sphere. Each compound has eleven spherical lobes. The simulator solves simultaneous compressive loads with one closest point per lobe. It reports their sum, which can exceed the magnitude of the resultant. Lobe overlap affects stiffness. The renderer uses identical centers and radii. [Load profiles](figures/shapes.pdf) show the examples. [Supplementary outcomes](figures/outcomes.pdf) show placement, timing and noise effects.

### Primary simulation interface

After building the library, run this example from the study directory.

```python
import numpy as np
from primary import sweep

case = dict(id=0, s=.78, R=15., f=0., phase=0.)
samples = np.empty((2400, 2))
for name, z, free, center in sweep(case, shape="star", samples=samples):
    print(name, "peak N", samples[:, 0].max())
```

The optional samples buffer records normal load and signed payout. Copy it before advancing the generator. Pass trace and events buffers for the reflex and ring as in the original experiments. Low-level experiments.episode preserves the old defaults for historical replays and separate hardware fixtures. The new comparison applies primary.REFERENCE explicitly.

| Results prefix | Design |
| --- | --- |
| motor_fit, motor_dev | Seed 61031, 128 cases, 13 gains per alternative followed by a fitted replay |
| motor_test, motor_ablation | Seeds 61033 and 72061, 1,024 cases each, matched gains and one-change controls |
| motor_grid | 1,186 admissible placements with an exact free template |
| motor_noise | Seed 61034, 256 cases, independent and correlated noise with and without obstacles |
| motor_holdout | Seed 82909, 256 additional placements using both rate and LIF drives |
| motor_stress | First 128 test cases on the rate drive, including time refinement, friction and calibration drift |
| shapes | Seed 54771, 128 common admissible placements at four shapes, seven policies including passive |

Match rows by dataset, stress and id. In these data, ei means smooth E–I, original means held E–I, guard means fixed-gain single LIF. Variation is the sum of absolute second differences of load divided by the sample interval in seconds. Binvar repeats the calculation on 10 ms maxima. Excess subtracts twice the peak from total force variation. Contact, passive_peak and action use mechanical step times in ms. A missing onset or response is −1. The changed flag for noI detects a difference in excitatory spike trains from the full network. RMS is measured in mm from the free tip trajectory. Comparisons use paired changes before taking medians.


## Reproduce locally

From this directory, set `PYTHON` on the make command line if the repository virtual environment is absent. The recorded run used Python 3.11.14, NumPy 2.4.6, Matplotlib 3.11.2 and Apple clang 21. C++17, a Unix shared-library toolchain, TeX Live with latexmk, newtx and IEEE conference fonts, Poppler, and FFmpeg with libx264 cover the full build. Plotting requires Times New Roman, both regular and bold, discoverable by Matplotlib. A missing font stops figure generation to prevent silent substitution. No GPU is needed. Run Make serially.

```sh
make check                   # Native library, independent checks and summaries
make paper                   # Refresh figures and typeset both documents
make movie                   # Regenerate the side-by-side numerical video
make package                 # Assemble the standalone LaTeX source ZIP
make reproduce               # Rerun original circular studies, then rebuild with saved follow-ups
```

`make check` writes `build/estimates.txt`, `build/comparisons.txt`, `build/host_trace.csv` and `build/integer_trace.csv`. `make reproduce` also runs the checks, typesetting, packaging and movie generation. The numerical and plotting code only needs NumPy and Matplotlib in Python. Unzip the TeX package into a clean directory, then run `latexmk -pdf main.tex` and `latexmk -pdf supplement.tex` there. The source archive includes all required tables and plots. The class is the same one used for the previous local manuscript and retains its original licensing header.

Run `make primary` to refresh the smooth circular study, its checks, package and movie. Use `python check_tables.py --write` only when intentionally updating the printed data after new results. The default check fails on stale rows. Replaying the published reference also runs legacy regression checks.

Use `make sensory` or the experiment-specific reproduction sections linked above to rerun follow-up studies. The manuscript build reads the saved hardware summaries and never connects to the board. The field audit recalculates the speed envelopes from both NPZ archives, checks the trial summaries and confirmation counts, and verifies the tables against the records. To refresh Table II after deliberately changing the field study, run `python field_evidence.py --write`. The plotted examples are the first paired draws for layouts 20 and 8. Their peak loads and work are checked against the trial archives.

## Earlier experiments and shared code

The remaining sections document the pre-smoothing benchmarks retained for reproducibility. Their controller names and table numbers describe the earlier experiment. For the current paper use the datasets above.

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

The PDF is anonymous and includes an AI-use acknowledgment. [IEEE RAS lists March 1, 2027 for IROS submissions](https://www.ieee-ras.org/event/2027-ieee-rsj-international-conference-on-intelligent-robots-and-systems-iros-70525/). [RoboSoft 2027](https://robosoft27.com/call-for-papers/) has closed contributed papers. The specific IROS 2027 template, review anonymity, page allowance and submission PDF checks must be reconfirmed from the final author kit. Confirm authorship, affiliations, funding, data release and the [IEEE AI disclosure](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/) with the human authors. This manuscript remains unsubmitted. The sensory substitution uses Loihi 1 with a simulated plant. The physical arm and full controller on chip remain untested.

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

[compare.py](compare.py) runs the gain and noise studies with the alternatives in [circuits.h](circuits.h). [fixed_reflex.h](fixed_reflex.h) is self-contained. [competition.py](competition.py) replays full and disconnected circuits with matched disturbances. [verify_matched.py](verify_matched.py) independently checks all six command jumps at every step of a test trajectory and replays the integer policy. [check_tables.py](check_tables.py) checks the original four circular tables across the paper and supplement. [field_evidence.py](field_evidence.py) checks the four additional tables.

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

Use `episode(case, methods=["passive","ei"], spiking=True, events=ring, trace=tr)` with a writable uint8 ring buffer of shape (2400, 120) and a float64 reflex buffer of shape (600, 64). Copy each buffer before advancing to the next controller. This is the original held E–I controller. The rhythm comes from a single propagating impulse and has no external phase drive. Fixed weights computed at initialization compensate for the response of the synaptic filters at the target frequency. Only spike events feed the filters. The six-second design uses 400 Hz and four readout stages. Set poles=3 for the ablation. Other periods require a redesign of the propagation delay and readout weights. The reference experiments retain the rate drive by default.

After make build/arm.so, run spiking.py to reproduce both ensembles. They use identical world coordinates and sensor noise across drives, with each drive calibrated in free space. Tracking errors compare with the original rate trajectory. Relief and response timing use each drive's own passive trial. The stress column identifies rate, three (three filters) and lif (four filters). Free TV is velocity variation on a clear sweep in mm/s. The cells column counts reflex events and ring counts CPG spikes. The full-cycle raster now appears in Figure 3. Their [original plot](figures/failure.pdf) remains available.
