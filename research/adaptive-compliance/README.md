# Adaptive Compliance

Can repeated tendon feedback teach an arm **when to yield** on its next revolution?
Start with the [paper review](../../manuscript/adaptive-compliance/README.md), [recording index](../../data/adaptive-compliance/manifest.csv), [numerical study](../../numeric-rigidlink/research/adaptive-compliance/README.md) or [physical replay](../../data/adaptive-compliance/experiments/series15/video/SpiRob-15-laps.mp4).
The [controller core](../../control_core/README.md) consumes raw loads from
[stream-gpio](../../stream-gpio/README.md). Both use the root pins.json.
The private dataset and paper travel separately from Git.

## What the evidence says

| Question | Evidence | Interpretation |
|---|---|---|
| Does learning reduce simulated contact? | [128 sites](../../numeric-rigidlink/research/adaptive-compliance/LEARNING.md), eight laps | Reported mean normal impulse fell from 0.335 to 0.168 N s. Only 96 sites improved at every transition. Inspect path deviation too. |
| Can the arm forget? | [Relocation, pairs and failures](../../numeric-rigidlink/research/adaptive-compliance/RELOCATION.md) | Decay reduces persistence at an empty site and can cost relief at the new one. |
| Is tendon feedback selective? | [Early study](docs/early-study.md) and [predictor replay](docs/DEPLOYMENT.md) | Clear sweeps triggered the original detector. Replay trades sensitivity for fewer false events. |
| Did the physical arm adapt? | [15-lap table](../../data/adaptive-compliance/experiments/series15/series15.metrics.csv) | Seven teaching events. Mean peak learned request rose from 0.024 to 0.057 N. Tension slew rose 13% and command slew rose 17%. Smoother physical compliance remains unproven. |

## Follow one physical lap

1. [Spiking motion](experiment/spiking_motion.py) produces phase. [Tracking](experiment/marker_circle.py) uses a free tip marker and measured base. [Pacing](experiment/paced.py) computes tendon targets. The physical target radius is 55 mm with a nominal 40 s revolution.
2. [Motor copy](experiment/motor_copy.py) predicts systematic load residuals. [Teacher](experiment/adaptive_laps.py) and [Loihi transport](deployment_loihi/README.md) separate local immediate response from delayed board teaching. The network does not receive the sphere position.
3. [Phase memory](experiment/phase_memory.py) associates a recent tension rise and coactive sensory channels with up to six preceding phase bins and the current bin. Each of 120 bins stores six relief weights. The host reads rounded weights, decays stored credit by 20% on a training visit and caps the request at 0.018 kgf per tendon. The host owns learning. Loihi 1 supplies sensory spikes.
4. [Lap analysis](experiment/lap_metrics.py) uses measured crossings. [Comparison](analysis/compare.py) validates all three laps per block and checks the applied first-cycle rows against the previous checkpoint. The [movie](animation/movie.py) shows measured markers and applied weights. Obstacle pose and direct physical contact force were unavailable.

## Reproduce offline

Use Python 3.11 with [the environment snapshot](requirements-offline.txt). Restore the private data directory at its documented location. Run the following from this folder when ready. No target opens the hardware or connects to a board.

| Command | Purpose |
|---|---|
| `make integrity` | SHA-256 checks of the frozen data snapshot |
| `make physical` | Compare laps 1–5 and 11–15 and check both output files byte for byte |
| `make early` | Recalculate 13 measured laps, chip alignment, weights and plots |
| `make replay` | Refit motor copy, run the command-feature ablation and compare replay JSON |
| `make movie` | Recreate the physical replay and closing figure using FFmpeg with libx264 and Times New Roman |
| `make numerical` | Rebuild the plant and studies, verify tables and draw figures |
| `make tests` | Run the controller unit tests without motion |

Working outputs go to [working](../../data/adaptive-compliance/working/). Use an absolute interpreter path when overriding PYTHON. Comparisons are strict. Investigate differences in versions, rounding or seeds before replacing any reference. See [migration notes](docs/MIGRATION.md) for limitations. No runtime verification was performed during organization.

## Next experiment

Pair learning-enabled and frozen-weight conditions at matched obstacle placements. Record obstacle pose and independent contact force. Report lap time, tracking error, radius and both slew metrics even if contact decreases. Retain aborted blocks separately. No fresh run is part of this migration.
