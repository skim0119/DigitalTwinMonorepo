"""Separate recording for missing conditions after L2 run 20261221T031716Z."""

from pathlib import Path
import sys
import argparse
import numpy as np
from experiment.mechanism_study import schedule, StudyGuard, BASE, ROOT, record


def remaining():
    original = schedule()
    start = next(
        i for i, (name, _, _) in enumerate(original) if name == "test1_m0_rise"
    )
    return [original[0], *original[start:]]


def collect(rig):
    guard = StudyGuard()
    rig.log(
        dict(
            kind="marker_layout",
            names=list(guard.markers),
            rings=[7, 19],
            study="mechanism-l2-v1",
            continuation_of="20261221T031716.422622Z",
            new_initialization=True,
            cutoff_kgf=guard.cutoff,
        )
    )
    record(rig, remaining(), False, cycles=guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "collect"), nargs="?", default="plan")
    args = parser.parse_args()
    steps = remaining()
    print(
        "New baseline and 20 remaining actions",
        sum(d for _, d, _ in steps),
        "s plus",
        StudyGuard.window,
        "s qualification",
        flush=True,
    )
    if args.mode == "plan":
        return
    sys.path.insert(0, str(ROOT / "research/plasticity-estimation/support"))
    from homing import run_on_hardware

    dest = Path.home() / "spirob_py_code/data/staging" / "plasticity-estimation" / "mechanism-l2"
    dest.mkdir(parents=True, exist_ok=True)
    run_on_hardware(
        collect,
        actions=np.stack([u - BASE for _, _, u in steps]),
        mode="remaining-l2",
        data=dest,
        config=ROOT / "pins.json",
        seed=0,
        force_cap=StudyGuard.cutoff,
    )


if __name__ == "__main__":
    main()
