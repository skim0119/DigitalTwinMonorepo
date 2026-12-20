"""Opposed K diaphragms with a floating rigid mid-ring and free end hubs."""

import os
import numpy as np
from solid import Solid, OUT, order

assert order == 2 and not os.getenv("SAVE_STATES")
root = OUT.parent / "opposed"
root.mkdir(exist_ok=True)
m = Solid("K", 4, 0.55, 0.95, 7, paired=True)
rows, fields = m.cycle(0.25)
np.savez(
    root / "pair.npz",
    rows=rows,
    fields=fields,
    X=m.X[m.loop],
    warp=m.warp[m.loop],
    wet=2 * len(m.edges) + 1,
)
