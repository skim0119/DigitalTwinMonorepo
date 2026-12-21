"""Paired loading rates with identical unloading and extended observed recovery."""

import argparse
import sys
from pathlib import Path
import numpy as np

from experiment.guarded_cycles import CycleGuard, CUTOFF, WINDOW
from experiment.history_transfer import BASE, record, target
from experiment.retune import ROOT

# Counterbalance direction, level and loading rate. Second block reverses order.
DESIGN = (
    (0, 0.45, 0.1),
    (5, 1.0, 0.3),
    (0, 1.0, 0.1),
    (5, 0.45, 0.3),
    (0, 1.0, 0.3),
    (5, 0.45, 0.1),
    (0, 0.45, 0.3),
    (5, 1.0, 0.1),
)


class ThreeMarkerGuard(CycleGuard):
    """Only for a physically removed L3 cluster. Never auto-select on dropout."""

    markers = ("arm_base", "arm_L1", "arm_tip")

    def update(self, entry, now):
        if any(b["name"] == "arm_L3" for b in entry["bodies"]):
            raise RuntimeError("Unexpected L3 in three-marker configuration")
        super().update(entry, now)

    def geometry(self, a):
        from scipy.spatial.transform import Rotation

        r = Rotation.from_quat(a[:, 3:])
        p = r[0].inv().apply((a[2, :3] - a[0, :3]) * 1000)
        rel = r[:2].inv() * r[2]
        spans = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1) * 1000
        if self.origin is None:
            self.origin = p, rel, spans
        travel = np.linalg.norm(p - self.origin[0])
        angle = np.max(np.degrees((self.origin[1].inv() * rel).magnitude()))
        shortening = self.origin[2] - spans
        radius = np.linalg.norm(p[:2])
        if (
            (spans > [59, 219]).any()
            or (spans < [50, 190]).any()
            or (shortening > 4).any()
            or angle > 26
            or travel > 70
            or radius > 75
            or p[2] > -235
        ):
            raise RuntimeError(
                f"Three-marker motion limit {spans} {angle} {travel} {p}"
            )
        self.factor = float(
            np.clip(
                min(
                    1.0,
                    1 - (spans[0] - 58.35) * 0.55,
                    1 - (max(shortening) - 2) * 0.4,
                    1 - (travel - 52) * 0.035,
                    1 - (radius - 56) * 0.04,
                    1 - (angle - 12) * 0.08,
                    1 - (p[2] + 240) * 0.1,
                ),
                0.35,
                1.0,
            )
        )


def schedule(block):
    if block not in (1, 2):
        raise ValueError("Expected block 1 or 2")
    steps = [("baseline", 12.0, BASE)]
    for i, (motor, peak, rate) in enumerate(
        DESIGN if block == 1 else reversed(DESIGN), 1
    ):
        tag = f"b{block}_{i}_m{motor}_p{round(100 * peak)}_r{round(100 * rate)}"
        load = target(motor, peak)
        delta = peak - BASE[motor]
        steps.extend(
            [
                (tag + "_rise", delta / rate, load),
                (tag + "_hold", 8.0, load),
                (tag + "_release", delta / 0.15, BASE),
                (tag + "_recover", 180.0 if peak == 1.0 else 90.0, BASE),
            ]
        )
    steps.append(("final", 5.0, BASE))
    return steps


def score(path, block):
    import json
    from collections import defaultdict

    data = defaultdict(list)
    complete = False
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("kind") == "sample":
                data[row["sequence_phase"]].append(row)
            if row.get("kind") == "complete":
                complete = True
            if row.get("kind") == "abort":
                complete = False
    passed = complete
    for name, _, u in schedule(block):
        if not name.endswith("_hold"):
            continue
        tag = name[:-5]
        up, hold, down, tail = [
            data[tag + "_" + s] for s in ("rise", "hold", "release", "recover")
        ]
        if not all([up, hold, down, tail]):
            print(tag, "missing phases")
            passed = False
            continue
        m = int(u.argmax())
        level = np.median([r["load"][m] for r in hold if r["t"] >= hold[-1]["t"] - 2])
        t = np.array([r["t"] for r in tail])
        force = np.array([r["load"] for r in tail])
        ok = (
            abs(level - u[m]) <= 0.05
            and t[-1] - t[0] >= (179 if u[m] == 1.0 else 89)
            and np.diff(t).max() < 0.25
            and np.max(abs(force[t >= t[0] + 5] - BASE)) <= 0.05
            and all(
                r["scale"] >= 0.99 and not r["return_only"]
                for r in up + hold + down + tail
            )
        )
        passed &= bool(ok)
        print(
            tag,
            f"hold {level:.3f} kgf, recovery {t[-1] - t[0]:.2f} s",
            "OK" if ok else "FLAG",
        )
    return passed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode", choices=["plan", "collect", "score"], default="plan", nargs="?"
    )
    ap.add_argument("--block", type=int, choices=(1, 2), default=1)
    ap.add_argument("--log", type=Path)
    ap.add_argument(
        "--l3-removed", action="store_true", help="Only with L3 physically removed"
    )
    args = ap.parse_args()
    if args.mode == "score":
        if not args.log:
            ap.error("score requires --log")
        sys.exit(0 if score(args.log, args.block) else 1)
    if args.log:
        ap.error("--log is only for score")
    steps = schedule(args.block)
    print(
        f"Block {args.block}: {sum(d for _, d, _ in steps):.1f} s plus {WINDOW:g} s qualification"
    )
    if args.mode == "plan":
        for name, d, u in steps:
            print(name, round(d, 2), u.tolist())
        return
    sys.path.insert(0, str(ROOT / "research/plasticity-estimation/support"))
    from homing import run_on_hardware

    dest = Path.home() / "spirob_py_code/data/staging" / "plasticity-estimation" / "recovery"
    dest.mkdir(parents=True, exist_ok=True)
    guard = ThreeMarkerGuard() if args.l3_removed else CycleGuard()

    def collect(rig):
        rig.log(dict(kind="marker_layout", names=list(guard.markers)))
        record(rig, steps, False, cycles=guard)

    run_on_hardware(
        collect,
        actions=np.stack([u - BASE for _, _, u in steps]),
        mode=f"recovery-study-b{args.block}",
        data=dest,
        config=ROOT / "pins.json",
        seed=0,
        force_cap=CUTOFF,
    )


if __name__ == "__main__":
    main()
