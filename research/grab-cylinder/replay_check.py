"""Replay a saved horizontal R16 search through the local motor model."""
import argparse
import json
from pathlib import Path

import numpy as np

from goals import trace
from path_rollout import HZ, NEWTONS_PER_KGF, REST, command_table, controls
from pathway import rms
from plant import Arm
from posture import CASES
from rig_plan import motor_forces, scene, warm_start


def check(folder, sign):
    result = json.loads((folder/f"result-{sign:+}.json").read_text())
    center, axis, radius = CASES["horizontal"]
    target = scene(dict(cylinder=f"arm_cyl_{radius}mm", length_mm=180),
                   dict(center_mm=center, axis=np.asarray(axis, dtype=float)))
    arm = Arm(target, device="cpu")
    warm_start(arm)
    table, _ = command_table(result["knots"])
    sim = trace(arm, motor_forces(table), 1)
    local = sim["poses"][:, :, :3]*1000
    with np.load(folder/f"motion-{sign:+}.npz") as saved:
        remote = saved["xyz"]
        goal = saved["target"]
    error = np.linalg.norm(local-remote, axis=2)
    # Reproduce the pre-unification search input for the exact same knots.
    # Compare equal wall-clock ticks, excluding the extra motor table sample.
    old = Arm(target, device="cpu")
    old.advance(np.tile(REST*NEWTONS_PER_KGF, (HZ, 1)))
    direct, _ = controls(result["knots"])
    legacy, _ = old.advance(direct*NEWTONS_PER_KGF)
    mismatch = np.linalg.norm(legacy[:,:,:3]*1000-local[:len(legacy)], axis=2)
    stats = dict(result["report"], cpu_vs_gpu_rms_mm=float(np.sqrt(np.mean(error**2))),
                 legacy_rms_mm=float(np.sqrt(np.mean(mismatch**2))),
                 legacy_peak_mm=float(mismatch.max()),
                 cpu_vs_gpu_max_mm=float(error.max()),
                 cpu_vs_gpu_final_mm=float(rms(local[-1],remote[-1])),
                 cpu_wrap_deg=float((sign*sim["turn_deg"][-HZ:]).min()),
                 cpu_vs_goal_mm=float(rms(local[-1], goal)))
    print(sign, stats, flush=True)
    (folder/f"replay-{sign:+}.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    np.savez_compressed(folder/f"cpu-{sign:+}.npz", xyz=local, motor_kgf=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--signs", type=int, nargs="+", default=[-1,1], choices=(-1,1))
    args = parser.parse_args()
    for d in args.signs:
        check(args.folder,d)
