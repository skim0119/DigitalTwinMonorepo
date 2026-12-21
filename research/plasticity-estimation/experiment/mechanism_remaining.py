"""Separate recording for missing conditions after L2 run 20261221T031716Z."""

from pathlib import Path
import sys
import argparse
import numpy as np
from experiment.mechanism_study import schedule, StudyGuard, BASE, ROOT, record


class RecordingGuard(StudyGuard):
    """Longer gaps are admissible only with actuation suspended."""

    recording_timeout = 0.350
    qualification_gap = recording_timeout
    rise_limit = 0.10
    suspend_at = 0.160

    def __init__(self):
        super().__init__()
        self.suspended = False
        self.gap_count = 0
        self.restart_at = None
        self.restart_n = 0
        self.pause_start = None

    def timing(self, now, stamp=None):
        if self.previous is None:
            return
        age = now - self.fresh
        gap = age
        if stamp is not None:
            if stamp <= self.previous[1]:
                raise RuntimeError("Non-increasing pose timestamp")
            gap = max(gap, (stamp - self.previous[1]) * 1e-9)
        self.longest = max(self.longest, gap)
        if age < 0 or gap >= self.recording_timeout:
            raise RuntimeError(f"Tracking timeout {gap:.4f} s")
        if gap >= self.suspend_at:
            if not self.suspended:
                if self.qualified and gap >= 0.215:
                    raise RuntimeError("Late tracking interlock")
                self.suspended = True
                self.gap_count += 1
                self.pause_start = now
            self.restart_at = None
        if self.suspended and now - self.pause_start > 1.0:
            raise RuntimeError("Tracking did not stabilize")

    def update(self, entry, now):
        n = self.n
        super().update(entry, now)
        if self.suspended and self.n > n:
            if self.restart_at is None or now - self.prior_valid > 0.045:
                self.restart_at = now
                self.restart_n = self.n
            self.prior_valid = now
            if now - self.restart_at >= 0.060 and self.n - self.restart_n >= 3:
                self.suspended = False

    def constrain(self, now, actual, desired):
        result = super().constrain(now, actual, desired)
        if self.suspended:
            raise RuntimeError("Target requested while suspended")
        return result


def remaining():
    original = schedule()
    start = next(
        i for i, (name, _, _) in enumerate(original) if name == "test1_m0_rise"
    )
    return [original[0], *original[start:]]


def collect(rig):
    guard = RecordingGuard()
    rig.log(
        dict(
            kind="marker_layout",
            names=list(guard.markers),
            rings=[7, 19],
            study="mechanism-l2-v1",
            continuation_of="20261221T031716.422622Z",
            new_initialization=True,
            suspend_at_s=guard.suspend_at,
            recording_timeout_s=guard.recording_timeout,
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

    dest = (
        Path.home()
        / "spirob_py_code/data/staging"
        / "plasticity-estimation"
        / "mechanism-l2"
    )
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
