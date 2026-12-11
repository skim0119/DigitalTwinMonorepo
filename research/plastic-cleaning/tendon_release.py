"""Regenerate the manuscript's paired, zero-force observations."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "numeric-rigidlink"
sys.path.insert(0, str(ROOT))
from rotations import rotation_log
from solvers.overdamped import OverdampedSpiRob
from spirob.config import load_config, overdamped_parameters

config = load_config(ROOT / "configs/fitted/arm-v2-120826.json")
params = overdamped_parameters(config)
params["geometry_file"] = ROOT / "assets/taper_arm_geometry_joint.csv"
steps = config["solver"]["substeps"]
plant = OverdampedSpiRob(**params, substeps=steps)
initial = plant.ends[-1].copy()


def hold(arm, tendon, force, seconds):
    command = np.zeros((steps, 6))
    command[:, tendon - 1] = force
    for _ in range(round(seconds / arm.frame_dt)):
        arm.advance_frame(command)


def observe(label, arm):
    bends = np.linalg.norm(rotation_log(arm.material.reference)[:, :2], axis=1)
    rms = np.degrees(np.sqrt(np.mean(bends**2)))
    distance = 1000 * np.linalg.norm(arm.ends[-1] - initial)
    print(f"{label}: {rms:.9g} deg RMS plastic bend, {distance:.3f} mm tip shift", flush=True)


for force in (3, 23, 50):
    arm = deepcopy(plant)
    hold(arm, 5, force, 10)
    observe(f"T5 {force} N loaded", arm)
    hold(arm, 5, 0, 4)
    observe("unloaded", arm)

# Start the reversal from the same rested material and viscoelastic state.
hold(arm, 5, 0, 36)
observe("40 s after T5 release", arm)
for duration in (6, 10, 14, 18):
    trial = deepcopy(arm)
    hold(trial, 2, 50, duration)
    hold(trial, 2, 0, 40)
    observe(f"T2 50 N for {duration} s then 40 s unloaded", trial)
idle = deepcopy(arm)
hold(idle, 2, 0, 58)
observe("idle control after another 58 s", idle)
