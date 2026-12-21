"""One continuous Base/L2/Tip acquisition. Only 'collect' opens hardware."""

import argparse
import sys
from pathlib import Path
import numpy as np
from experiment.range_l2 import ThreeMarkerGuard
from experiment.history_transfer import BASE, record, target
from experiment.retune import ROOT

# Each row defines a peak in kgf, loading rate in kgf/s and hold duration in s.
# Visit both directions, swapping which leads for each combination on repetition.
CELLS = (
    (0.30, 0.10, 2),
    (0.45, 0.05, 12),
    (0.30, 0.05, 12),
    (0.45, 0.10, 2),
    (0.45, 0.05, 2),
    (0.30, 0.10, 12),
    (0.30, 0.05, 2),
    (0.45, 0.10, 12),
)


class StudyGuard(ThreeMarkerGuard):
    cutoff = 0.75

    def update(self, entry, now):
        if any(b["name"] == "arm_L1" for b in entry["bodies"]):
            raise RuntimeError("Unexpected L1 in Base/L2/Tip installation")
        super().update(entry, now)

    def constrain(self, now, actual, desired):
        if (
            not np.isfinite(desired).all()
            or desired.min() < 0.099999
            or desired.max() > 0.450001
            or np.count_nonzero(desired > 0.100001) > 1
            or max(desired[1:5]) > 0.100001
        ):
            raise RuntimeError("Outside mechanism study envelope")
        return super().constrain(now, actual, desired)


def schedule():
    steps = [("baseline", 12.0, BASE)]
    for block in (1, 2):
        # Reverse cell order on repetition apart from a common terminal
        # conditioning pull, which precedes each long recovery.
        order = list(range(8)) if block == 1 else [6, 5, 4, 3, 2, 1, 0, 7]
        for cell in order:
            peak, rate, dwell = CELLS[cell]
            motors = (0, 5) if (cell + block) % 2 else (5, 0)
            for j, motor in enumerate(motors):
                tag = f"b{block}_c{cell}_m{motor}_"
                f = target(motor, peak)
                recovery = 90.0 if cell == 7 and j == 1 else 10.0
                steps.extend(
                    [
                        (tag + "rise", round((peak - 0.1) / rate, 3), f),
                        (tag + "hold", float(dwell), f),
                        (tag + "release", round((peak - 0.1) / 0.10, 3), BASE),
                        (tag + "recover", recovery, BASE),
                    ]
                )
        # Unseen partial unload and reload. Use both orders with no state reset.
        for j, motor in enumerate((0, 5) if block == 1 else (5, 0)):
            tag = f"test{block}_m{motor}_"
            for phase, duration, force in (
                ("rise", 3, 0.40),
                ("hold", 2, 0.40),
                ("down", 2, 0.20),
                ("pause", 2, 0.20),
                ("reload", 2, 0.40),
                ("high", 2, 0.40),
                ("release", 3, 0.10),
                ("recover", 60 if block == 2 and j == 1 else 10, 0.10),
            ):
                steps.append((tag + phase, float(duration), target(motor, force)))
    steps.append(("final", 6.0, BASE))
    last = BASE
    for name, d, u in steps:
        if (
            not np.isfinite(u).all()
            or d <= 0
            or min(u) < 0.1
            or max(u) > 0.45
            or max(u[1:5]) > 0.1
            or np.count_nonzero(u > 0.1) > 1
            or np.max(abs(u - last)) / d > 0.100001
        ):
            raise ValueError(name)
        last = u
    return steps


def collect(rig):
    guard = StudyGuard()
    rig.log(
        dict(
            kind="marker_layout",
            names=list(guard.markers),
            rings=[7, 19],
            study="mechanism-l2-v1",
            cells=CELLS,
            cutoff_kgf=guard.cutoff,
        )
    )
    record(rig, schedule(), False, cycles=guard)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "collect"), nargs="?", default="plan")
    args = parser.parse_args()
    steps = schedule()
    print(
        f"Base/L2/Tip only. {sum(s[1] for s in steps):g} s + {StudyGuard.window:g} s qualification. 0.45 kgf peak.",
        flush=True,
    )
    if args.mode == "plan":
        for name, d, u in steps:
            print(name, d, *u)
        return
    sys.path.insert(0, str(ROOT / "research/plasticity-estimation/support"))
    from homing import run_on_hardware

    dest = Path.home() / "spirob_py_code/data/staging" / "plasticity-estimation" / "mechanism-l2"
    dest.mkdir(parents=True, exist_ok=True)
    run_on_hardware(
        collect,
        actions=np.stack([u - BASE for _, _, u in steps]),
        mode="mechanism-l2",
        data=dest,
        config=ROOT / "pins.json",
        seed=0,
        force_cap=StudyGuard.cutoff,
    )


if __name__ == "__main__":
    main()
