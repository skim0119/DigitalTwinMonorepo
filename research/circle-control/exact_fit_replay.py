"""Generate a force replay using the archived case-12 solver and fitted parameters."""
import csv

import numpy as np

import simulate_circle as sim

from case12 import robot, NATIVE_FROM_MODEL
from experiment_runner.table import parse_table

output = sim.HERE / "exact-fit-figure-eight"
sim.robot = robot
sim.FD_STEP = 0.5
output.mkdir(parents=True, exist_ok=True)
sim.trial("mpc", 2, output, sim.BASELINE_AMPLITUDE, -258.6, "figure-eight")

trace = np.genfromtxt(output / "mpc_2.csv.gz", delimiter=",", names=True)
order = NATIVE_FROM_MODEL + 1
actuation = output / "actuation_kgf.csv"
with actuation.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["time_s", *(f"tendon_{i}" for i in range(1, 7))])
    for row in trace:
        writer.writerow([f"{row['t']:.6f}", *(f"{row[f'cmd_{i}']:.6f}" for i in order)])
    writer.writerow(["95.000000", *(f"{trace[-1][f'cmd_{i}']:.6f}" for i in order)])
table = parse_table(actuation.read_bytes(), "force", "kgf", optional_tendons=True)
assert table.duration == 95 and len(table.times) == len(trace) + 1
assert all(np.allclose(table.values[k], [row[f"cmd_{i}"] for i in order]) for k, row in enumerate(trace))
print("Force range kgf", min(map(min, table.values)), max(map(max, table.values)), flush=True)
