# When to Give Slack

Numerical study of a tapered SpiRob following a circle under six prescribed motor shortenings. [Paper](paper.pdf) · [Video](demo.mp4) · [Research log](PROGRESS.md) · [Proposed validation](HARDWARE.md)

The test controller uses a tension template, command phase, two projections, one signed integer leaky integrate-and-fire state, and a payout filter. No trajectory optimization or learned model is required. The native plant is a deliberately reduced solver for this study. It uses [the project's measured geometry](../../assets/taper_arm_geometry_joint.csv) and independent motor springs. The Newton or fitted plastic models are not needed. The program never accesses hardware.

## Reproduce locally

From this directory, set `PYTHON` on the make command line if the repository virtual environment is absent. The recorded run used Python 3.11.14, NumPy 2.4.6, Matplotlib 3.11.2 and Apple clang 21. C++17, a Unix shared-library toolchain, TeX Live with latexmk, newtx and IEEE conference fonts, Poppler, and FFmpeg with libx264 cover the full build. No GPU is needed. Run Make serially.

```sh
make check                   # Native library, independent checks and summaries
make paper                   # Refresh figures from stored cases, typeset six pages
make movie                   # Regenerate the side-by-side numerical video
make package                 # Assemble the standalone LaTeX source ZIP
make reproduce               # Replace all CSVs by rerunning the entire experiment
```

`make check` writes `build/estimates.txt` and a host trace. `make reproduce` also runs the checks, paper and movie. The numerical and plotting code only needs NumPy and Matplotlib in Python. The TeX-only package can be built with `latexmk -pdf main.tex` in a clean directory containing the two TeX files, ieeeconf.cls and figures/. The class is the same one used for the previous local manuscript and retains its original licensing header.

## Evidence and code

| File | What to inspect |
| --- | --- |
| arm.cpp | Kinematics, tapered contact, force balance, measurement delay and event logic |
| study.py | Native interface, sensor samples and task scores |
| experiments.py | Placement seeds, exclusion rule, paired noise, mechanical and control baselines |
| coupling.py | Offline gradient diagnostic on passive shapes at peak and first event |
| verify.py | Independent reference recurrence, matched soft transmission, gradient and outcome checks |
| analysis.py | Paired estimates and 10,000-placement-bootstrap intervals |
| figures.py and movie.py | Vector figures and animation made from solver states |
| results/paired.csv | Sample A, 512 accepted geometries, noiseless calibration |
| results/confirm.csv | Sample B, 512 new geometries for the filtered output |
| results/guard.csv | Sample C, 1,024 new geometries for the sign gate and comparison controllers |
| results/grid.csv | 1,186 valid placements out of 1,701 cells, three radial offsets |
| results/diagnostic.csv | Local force-to-residual transfer at passive states in A |
| results/stress.csv and clear.csv | Exploratory A parameter sweeps and clear controls |
| results/transfer.csv and blank.csv | C stress tests and no-obstacle controls |

Match by sample, stress and id, never by row number alone. The proposal index is zero-based, with offsets 10000 for B and 20000 for C. Noise uses seed 29134 + id. The grid uses a separate enumeration. Clear runs inherit case labels but remove the sphere. `lif` means the advanced projection alone. `guard` is the final gated LIF. `guardSmooth` applies the two-stage output filter. `rate` uses continuous drive. Its nonzero updates are not spikes. `soft` is matched to nominal free motion only. The grid and demonstrations use the A calibration convention. Columns are stored to 12 significant digits. Small numerical differences can change threshold crossings across platforms.

The simulator returns one row per 10 ms. Columns 0–5 are cable tensions, 6–68 the 21 centerline nodes flattened in xyz order, 69 the active candidate span, 70–71 the transverse normal, 72 the minimum signed gap over the tick, 73–74 peak and integrated normal force, 75 signed payout, 76 input residual, 77 signed event or rate drive, 78 peak tendon tension and 79 integer charge. Positions and payouts use mm, force N and time s. A missing sphere uses a large positive gap sentinel. Samples of pose and tension come from the start of the last mechanical substep.

In CSVs, s denotes the station fraction, R the sphere radius, f the signed offset fraction and phase the azimuth in radians. Peak and impulse refer to normal contact. RMS and end denote 3-D tracking RMS and maximum final-half-second error. Speed is peak sampled tip speed, tv is total variation of velocity, lag is maximum angular lag in radians and rmin is minimum projected radius. Active counts nonzero event or rate inputs, update counts payout changes above 0.001 mm, and slack is the fraction of channel samples at zero tension. Onset and first are zero-based contact and event tick indices with −1 indicating absence.

### Submission status

The PDF is anonymous and includes an AI-use acknowledgment. [IEEE RAS lists March 1, 2027 for IROS submissions](https://www.ieee-ras.org/event/2027-ieee-rsj-international-conference-on-intelligent-robots-and-systems-iros-70525/). [RoboSoft 2027](https://robosoft27.com/call-for-papers/) has closed contributed papers. The specific IROS 2027 template, review anonymity, page allowance and submission PDF checks must be reconfirmed from the final author kit. Confirm authorship, affiliations, funding, data release and the [IEEE AI disclosure](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/) with the human authors. This is an unsubmitted numerical manuscript. No chip benchmarking or physical validation has been performed.

## Neural circuit extension

Run `make build/arm.so` then `../../../.venv/bin/python neural.py` for the additional 1,024 paired draws (seed 72061, id offset 30000). Each draw includes passive drive, the gated single cell, full E–I and five ablations. The additional run is included in `make reproduce`. See [network.h](network.h), [trial scores](results/neural.csv) and [Figure 2](figures/response.pdf).

In the population rows use E + I for total spikes. The inherited spikes field is the sum of absolute net decoder inputs, and active counts ticks with nonzero net input. Column 77 of a solver trace holds that signed fractional decoder input. A writable NumPy float64 trace of shape (600,64) passed to episode records 32 binary emissions followed by 32 pre-reset potentials on each tick. Channel order is E+ (12), E− (12), I+ (4), I− (4). A buffer is reused on the next episode, so copy it to retain a trace. Figure 2 replays the two examples directly. The neural simulator is floating point and has not been ported to Loihi.
