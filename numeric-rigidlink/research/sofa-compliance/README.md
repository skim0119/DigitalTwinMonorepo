# SpiRob controller transfer to SOFA

[Animation](comparison.mp4) · [Comparison figure](comparison.pdf) · [All 57 rows](results.csv)

**The fast sensory reflex advanced payout in the FEM runs where both controllers responded. Peak force and successful passage depended strongly on the mechanical model and obstacle placement.** The same 13 mm harmonic shortening and 2 mm bias produced a median free tip radius of 42.42 mm in SOFA and 90.00 mm in the rigid-link model. This mismatch limits direct transfer. Neither physical arm calibration nor Loihi execution is part of this test.

## Matched world coordinates

We replayed the six encounters from the [sensory study](../adaptive-compliance/SENSORY.md), using the original obstacle coordinates, initial phases and gauge noise. Each set includes passive drive, smooth E–I and fast sensory E–I. Peak loads are the sum of normal reaction magnitudes in N. Delays run from the first passive load to 0.10 mm of absolute signed payout. A miss has no defined relief.

| Scene | Rigid fast peak | FEM passive | FEM smooth | FEM fast | FEM delay, smooth → fast |
|---|---:|---:|---:|---:|---|
| Distal | 0.519 | Miss | Miss | Miss | — |
| Middle | 1.927 | 1.674 | 1.604 | 1.583 | 1050 → 895 ms |
| Inward | 0.592 | Miss | Miss | Miss | — |
| Star | 2.231 | 0.255 | 0.255 | 0.255 | Neither reached 0.10 mm |
| Crescent | 1.426 | 0.598 | 0.598 | 0.598 | Neither reached 0.10 mm |
| Twisted S | 1.219 | 0.440 | 0.440 | 0.440 | 250 → 200 ms |

## Secondary experiment with translated obstacles

We translated the reference center to the same material station of the FEM free sweep at mid-cycle, preserving offset, shape, orientation and size. The 60% station had 7.93 mm of initial overlap, so it was excluded here. The animation shows the passive fixed-coordinate arm in that third panel instead. Left and middle panels always show fast sensory feedback at the original coordinates. The animation uses each solver's centerline and a common tapered surface rendering, with all three arms at the same scale.

| Scene | Passive N | Smooth N | Fast N | Delay, smooth → fast | Fast passed |
|---|---:|---:|---:|---|---|
| Distal | 0.845 | 0.716 | 0.706 | 717.5 → 622.5 ms | Yes |
| Inward | 0.979 | 0.979 | 0.979 | 957.5 → 662.5 ms | Yes |
| Star | 2.481 | 2.181 | 2.204 | 945 → 680 ms | No |
| Crescent | 2.117 | 1.466 | 1.594 | 627.5 → 432.5 ms | No |
| Twisted S | 1.566 | 1.390 | 1.601 | 550 → 487.5 ms | No |

All three controllers failed the passage criterion for the three translated compound shapes. Passage requires over 0.95 turns, minimum tip radius above 10 mm, and a final 0.5 s free of contact and within 5 mm of the corresponding free trajectory. The translated star nearly stopped the sweep. The twisted S produced a **2.27% higher** peak with the sensory reflex than with passive drive. These six illustrative scenes do not estimate performance over the full placement ensemble.

## Mechanical and controller assumptions

- [SOFA 26.06.00](https://github.com/sofa-framework/sofa/releases/tag/v26.06.00) with the bundled SoftRobots plugin and SofaPython3. The solid tapered mesh uses the measured outer diameters, a fixed base, 21 cross sections, 12 sectors and 720 tetrahedra. The bore and individual link details are omitted. Six barycentric tendon paths run at 74% of the section radius.
- Units are mm, N and s. The corotational linear elastic force field uses 1 MPa, assumed Poisson ratio 0.30, uniform nodal mass totaling 0.15 kg, stiffness-proportional damping 0.08 s and zero gravity. No parameters were fitted to the rigid-link force results. Axial compression, cable slack and different contact laws can all affect the comparison.
- Each SoftRobots CableConstraint receives a tensile impulse from the same 2 N/mm unilateral series spring evaluated at the current mapped path length. The FEM solver uses implicit Euler, sparse LDL and a frictionless constraint response. Contact is approximated by 101 overlapping centerline spheres with interpolated radii mapped to the deforming solid. This model cannot resolve surface indentation or pressure. The rigid solver instead uses a penalty law. Sharp first-contact peaks can depend on discretization.
- [controller.cpp](controller.cpp) calls the original spiking CPG, sensory cells, E–I update and motor equations at 400/100 Hz. Identical gains, thresholds, sample age and follower constants are used. One warm-up turn precedes each six-second trial. Each solver has its own free-motion tension template. The two active controllers receive the same noise realizations and their own subsequent simulated tensions.
- [verify.py](verify.py) reproduced all 28,800 samples of the original active payout traces to absolute tolerance 1e−12 mm. The FEM code checks the six cable impulses every step. [check_scene.py](check_scene.py) reproduced the translated star trajectory, gauges and loads with the fast circuit, with minimum signed volume ratio 0.502 across all integration steps.
- Distal sensitivity checks gave 0.706 N fast peak with the nominal mesh, 0.728 N at 18 sectors and 0.710 N at half step. Smooth peaks were 0.716, 0.745 and 0.743 N. Only circumferential resolution was varied. The half-step run averages reaction over each 2.5 ms control interval. This is a sensitivity check, not a convergence demonstration.

## Reproduce

Run from this directory on Apple Silicon with uv, Xcode command line tools, FFmpeg and the repository Python environment containing NumPy, Matplotlib and Times New Roman.

```sh
make setup
make compare
source env.sh
build/env/bin/python check_scene.py
```

Setup extracts the pinned SOFA archive and Python 3.12 environment under ignored `build/`. Run the Make targets in a fresh shell before sourcing the SOFA environment. `make compare` builds the shared controller, runs the rigid references, checks replay, computes free templates and all FEM trials, then writes the CSV, PDF and video. Raw traces remain in `build/all_*.npz`. They contain centerline coordinates and gauge tensions every 10 ms, load and payout every 2.5 ms, and obstacle centers and radii. `results.csv` uses empty cells for unavailable delays, misses and undefined relief. The six refinement rows appear last.
