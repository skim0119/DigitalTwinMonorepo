# Adaptive Compliance · numerical studies

Return to the [project guide](../../../research/adaptive-compliance/README.md) for physical experiments. Read [learning](LEARNING.md) and [relocation](RELOCATION.md) for the protocols, results and limitations. The original [progress log](PROGRESS.md) is historical.

The study runs six-second revolutions with a 10 ms gauge interval. These simulations and the 40 s physical controller are related variants. Do not pool their data. The contact impulse comes from the simulated plant.

| Source | Role |
|---|---|
| plant/ | Project-owned arm, baseline circuits, loop, mechanical interface and renderer |
| model.cpp | Observer, learning, contact and paired controller variants |
| study.py, calibration.py | Randomized sites, baselines and mismatch study |
| relocation.py, cluster.py | Site changes, forgetting and multiple obstacles |
| verify.py, check_relocation.py | Regression and consistency checks |
| plots.py, relocation_plot.py | Paper figures |
| demo.py, movie.py, synapses.py | Trajectories, animation and failure examples |

Use C++17, make and the [Python environment](../../../research/adaptive-compliance/requirements-offline.txt). From this directory use `make verify figures` and optionally `make movies` with FFmpeg, Pillow and macOS Times New Roman. The Makefile stages a private geometry copy and runs the original flat Python modules from [working/numerical](../../../data/adaptive-compliance/working/). The [six reference tables](../../../data/adaptive-compliance/simulation/reference/) stay untouched. Compare the CSVs before interpreting new figures. These instructions have not been executed since migration.
