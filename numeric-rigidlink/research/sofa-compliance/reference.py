# ruff: noqa: E402 -- the reference study resolves its assets relative to its directory
from pathlib import Path
import os
import sys
import numpy as np

home = Path.cwd()
os.chdir("../adaptive-compliance")
sys.path.insert(0, os.getcwd())
from movie import CASES
from sensory import PAIR
from primary import obstacle
from experiments import episode
from study import lengths, radii

for number, (case, title, shape, _) in enumerate(CASES):
    balls = obstacle(case, shape)
    samples = np.empty((2400, 2))
    data = dict(
        balls=balls,
        phase=case["phase"],
        title=title,
        s=case["s"],
        offset=case["f"]
        * (case["R"] + np.interp(case["s"] * lengths[-1], lengths, radii)),
        noise=np.random.default_rng(29134 + case["id"]).normal(0, 0.04, (600, 6)),
    )
    for m, z, ref, center in episode(
        case,
        methods=["passive", *PAIR],
        overrides=PAIR,
        spiking=True,
        samples=samples,
        balls=None if shape == "sphere" else balls,
    ):
        data["center"] = center
        data[m] = samples.copy()
        data[m + "x"] = z[:, 6:69].reshape(-1, 21, 3)
        data[m + "g"] = z[:, :6]
        data["free"] = ref[:, 6:69].reshape(-1, 21, 3)
        data["template"] = ref[:, :6]
    np.savez_compressed(home / f"build/rigid{number}.npz", **data)
