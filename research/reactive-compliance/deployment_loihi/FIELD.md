# Six spheres at five heights

[Animation](field.mp4) · [Trial data](field_results.csv) · [Two-sphere study](PATHS.md)

The first two obstacles retain their original positions. All dimensions are
in mm, with positive Z measured downward from the hanging mount.

| Sphere | X | Y | Z | Radius |
|---|---:|---:|---:|---:|
| A | −50 | −40 | 220 | 14 |
| B | 55 | 40 | 220 | 14 |
| C | −35 | 37 | 205 | 12 |
| D | 25 | −27 | 176 | 11 |
| E | 31 | 24 | 190 | 16 |
| F | −14 | −29 | 165 | 9 |

All six spheres are stationary and nonintersecting. Each trial starts clear.
The two path commands, free tension references and simulated LIF controller
use the same settings as the two-sphere study. No hardware was used.
There is one deterministic passive trial and 32 active trials per path
with 0.04 N gauge noise (seeds 29134–29165). The video shows seed 29134.
Red top-view disks mark loads above 1e-8 N during the displayed 10 ms
bin. The solver evaluates all six normal forces together every 2.5 ms.
The force curve shows the within-bin maximum sum of their magnitudes.

## Passive versus median feedback result

| Metric | Figure eight | Asymmetric loop |
|---|---:|---:|
| Peak summed load (N) | 0.815 → 0.632 | 1.543 → 0.780 |
| Total normal impulse (N s) | 1.341 → 1.100 | 1.500 → 1.145 |
| At least two simultaneous contacts (ms) | 200 → 190 | 332.5 → 52.5 |
| Maximum 3D separation from free tip (mm) | 24.70 → 32.40 | 43.98 → 42.83 |
| End separation (mm) | 0.07 → 2.35 | 0.002 → 0.29 |

Every active run reduced peak summed load and finished without contact.
The figure eight missed B in both conditions. The passive asymmetric loop
loaded B to 0.901 N, while all 32 active runs missed it. This is incidental
to the altered motion during contact. The controller has no obstacle map.
Sphere E produced the largest individual peak on both paths. These results
measure sensitivity to gauge noise at one layout. They do not establish
performance across arbitrary placements.

## Reproduction

Use the dependencies in PRESENTATION.md. Run from deployment_loihi.

```sh
mkdir -p build
c++ -O3 -std=c++17 -shared -fPIC paths.cpp -o build/paths.so
c++ -DPRESENTATION_LIGHT -O3 -std=c++17 -shared -fPIC ../../../numeric-rigidlink/research/reactive-compliance/render.cpp -o build/render.so
.venv/bin/python field.py
/usr/bin/python3 present.py --field
```

Edit the rows of field.py to change positions or radii. The study verifies
that reversing obstacle order preserves the passive force traces and that
the summed force agrees with the individual 400 Hz contact records.
