"""Select coherent episodes for playback or goal-conditioned imitation."""

from pathlib import Path
import json
import numpy as np
from target import read_target


class Repertoire:
    def __init__(self, directory):
        folder = Path(directory)
        self.target = read_target(folder / "scene.json")
        self.archive = json.loads((folder / "archive.json").read_text())
        self.unwind = self.archive.get("unwind", False)
        with np.load(folder / "episodes.npz") as data:
            self.data = dict(data)

    def sample(self, rng, count, *, elite=True, goal=-1, guide=0):
        """Draw a third, then a guide, then a whole episode. Relabel the goal."""
        d = self.data
        zones, guides = d["zone"], d["guide"]
        mask = d["elite"].copy() if elite else d["success"] & (zones >= 0)
        if goal != -1:
            mask &= zones == goal
        if guide:
            mask &= guides == guide
        if not mask.any():
            raise ValueError("No successful grasp for the selected zone and guide")
        ids = []
        for z in rng.choice(np.unique(zones[mask]), count):
            zone_mask = mask & (zones == z)
            g = rng.choice(np.unique(guides[zone_mask]))
            ids.append(rng.choice(np.flatnonzero(zone_mask & (guides == g))))
        batch = {key: value[ids] for key, value in d.items()}
        batch["observations"][:, :, -9:-6] = np.eye(3)[batch["zone"]][:, None, :]
        batch["observations"][:, :, -6:] = np.eye(7)[batch["guide"], 1:][:, None, :]
        return dict(id=np.array(ids), **batch)
