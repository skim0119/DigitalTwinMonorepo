"""Guarded return only, using the established recovery schedule and ring 7."""

import sys
from pathlib import Path
import numpy as np
from experiment.history_transfer import BASE, record, schedule
from experiment.mechanism_study import StudyGuard, ROOT


def recover(rig):
    guard = StudyGuard()
    guard.window = 12.0  # Standard recovery qualification, same as history_transfer.
    rig.log(dict(kind="marker_layout", names=list(guard.markers), rings=[7, 19]))
    record(rig, schedule(recover=True), True, cycles=guard)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "research/plasticity-estimation/support"))
    from homing import run_on_hardware

    dest = Path.home() / "spirob_py_code/data/staging" / "plasticity-estimation" / "mechanism-l2"
    dest.mkdir(parents=True, exist_ok=True)
    run_on_hardware(
        recover,
        actions=np.zeros((2, 6)),
        mode="preload-l2",
        data=dest,
        config=ROOT / "pins.json",
        seed=0,
        force_cap=StudyGuard.cutoff,
    )
