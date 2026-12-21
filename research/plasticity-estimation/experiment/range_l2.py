"""Paired loading rates with identical unloading and extended observed recovery."""

import argparse
import sys
from pathlib import Path
import numpy as np

from experiment.guarded_cycles import CycleGuard, CUTOFF, WINDOW
from experiment.history_transfer import BASE, record, target
from experiment.retune import ROOT

class ThreeMarkerGuard(CycleGuard):
    """Only for a physically removed L3 cluster. Never auto-select on dropout."""

    markers = ("arm_base", "arm_L2", "arm_tip")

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
            (spans > [136, 150]).any()
            or (spans < [115, 110]).any()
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
                    1 - (spans[0] - 134.5) * 0.55,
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


def schedule():
    steps=[('baseline',12.,BASE)]
    for group,peak,rise,hold,fall,rest in [('small',.20,1.5,2,1.5,5),('medium',.40,2,4,2,7),('large',.48,5,6,5,15)]:
        for i,motor in enumerate([0,5,5,0]):
            tag=f'{group}{i}_m{motor}_'
            f=target(motor,peak)
            steps.extend([(tag+'rise',rise,f),(tag+'hold',hold,f),(tag+'fall',fall,BASE),(tag+'recover',rest,BASE)])
    return steps+[('final',6.,BASE)]

def execute(dest,mode):
    from homing import run_on_hardware
    guard=ThreeMarkerGuard()
    guard.cutoff=.75
    guard.window=12.
    steps=schedule()
    for _,t,u in steps:
        assert min(u)>=.1 and max(u)<=.50 and sum(u)<=1.501 and t>=1
    def collect(rig):
        rig.log(dict(kind="marker_layout",names=list(guard.markers),rings=[7,19]))
        record(rig,steps,False,cycles=guard)
    dest.mkdir(parents=True, exist_ok=True)
    run_on_hardware(collect,actions=np.stack([u-BASE for _,_,u in steps]),mode=mode,data=dest,config=Path.cwd()/'pins.json',seed=0,force_cap=guard.cutoff)
