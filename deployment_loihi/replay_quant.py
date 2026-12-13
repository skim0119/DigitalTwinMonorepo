"""Replay the exact gauge history seen by the board through a float afferent."""

from pathlib import Path
import sys
import numpy as np


def replay(path):
    z = np.load(path)
    v = np.zeros(6)
    ready = np.zeros(6)
    spikes = np.zeros_like(z["spikes"])
    for i, e in enumerate(z["errors"]):
        v = 0.6 * v + np.maximum(abs(e) - 0.09, 0) * (i >= ready)
        fired = v >= 0.16
        ready[fired] = i + 5
        spikes[i] = fired
        v[fired] = 0
    mismatch = np.argwhere(spikes != z["spikes"])
    print(path.stem, len(mismatch), mismatch[:3].tolist())


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        for path in sorted(Path(folder).glob("*.npz")):
            replay(path)
