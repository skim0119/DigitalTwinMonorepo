# Two spheres on noncircular paths

[Video](paths.mp4) · [Trial data](path_results.csv)

The simulation compares free motion, passive contact and sensory LIF plus
directional E–I feedback. The same two stationary spheres of radius 14 mm
are present from the start of each contact run. Their centers in mount
coordinates are A (−50, −40, 220) and B (55, 40, 220) mm. Initial
overlap is rejected. Both contacts enter one coupled normal compliance
solve every 2.5 ms. The encounters here are sequential, with B first on
the figure eight and A first on the asymmetric loop.

The 120-cell LIF ring runs autonomously for a six-second period. To try
another periodic command, supply 120 equally spaced pairs of normalized
bend commands to weights() in paths.py, omitting the duplicate endpoint.
The readout compensates for the four existing filter poles through the
sixth harmonic. Sharp corners will be smoothed. These are bend commands,
not a Cartesian tracking guarantee. The reference is the simulated free tip.
The controller still needs one free tension trace per path. The path
changes the amplitude as well as the direction of the existing reflex
projection. The reference uses phase, so the two visits to the center of
the figure eight remain distinct. No obstacle coordinates enter feedback.

After a free warm-up cycle, feedback uses the original 20 ms delay and
0.04 N gauge noise. The deterministic passive condition runs once. Each
path has 32 active trials and 32 clear feedback controls with seeds 29134
through 29165. The video uses seed 29134. The table compares passive
against active medians. Force is the peak at each sphere. Impulse integrates
the sum of normal force magnitudes at every mechanical substep.

| Path | Peak A (N) | Peak B (N) | Impulse (N s) | End separation (mm) |
|---|---|---|---|---|
| Figure eight | 0.635 → 0.364 | 0.509 → 0.305 | 0.450 → 0.268 | 0.074 → 2.304 |
| Asymmetric loop | 0.185 → 0.173 | 1.618 → 0.467 | 0.697 → 0.177 | <0.001 → 0.009 |

All active trials unloaded both spheres by cycle end. None of the clear
controls triggered payout. Maximum 3D separation from the free tip rose
from 22.61 to 23.05 mm on the figure eight and fell from 52.35 to
31.96 mm on the loop. The video shows planar offset. The observed load
reductions apply to these two paths and placements. No physical hardware
was used.

## Reproduce from deployment_loihi

Use NumPy, Pillow, ffmpeg and the presentation fonts described in
[PRESENTATION.md](PRESENTATION.md).

```sh
mkdir -p build
c++ -O3 -std=c++17 -shared -fPIC paths.cpp -o build/paths.so
c++ -DPRESENTATION_LIGHT -O3 -std=c++17 -shared -fPIC ../../../numeric-rigidlink/research/reactive-compliance/render.cpp -o build/render.so
.venv/bin/python paths.py
/usr/bin/python3 present.py --paths
```
