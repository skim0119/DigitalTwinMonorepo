"""Recompute forecasts on logs cut before the first sample of each reversal."""

from collections import defaultdict
from pathlib import Path
import hashlib

import numpy as np

from recordings import read, trials
from forecast import forecast


def main():
    for line in Path("raw/SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((Path("raw") / name).read_bytes()).hexdigest() == digest
    archive = np.load("predictions.npz")
    previous = defaultdict(dict)
    maximum = 0
    count = 0
    for path in sorted(Path("raw").glob("transfer-collect*.jsonl")):
        full = read(path)
        cases = list(trials(full))
        for a in cases:
            # Read only the prefix and forecast every intervening block again.
            d = read(path, until=a.end)
            assert (
                d.t[-1] == a.end
                and d.pt[-1] <= a.end
                and d.phase[-1] == a.key + "_observe"
            )
            f = list(forecast(d, requested=a.key))[-1]
            assert f.key == a.key
            tracks = f.tracks
            assert np.array_equal(tracks["observer"], tracks["no_flow"])
            if a.block > 1:
                p = previous[a.block - 1][a.cond]
                b = previous[a.block - 1][
                    ("R" if a.cond[0] == "L" else "L") + a.cond[1]
                ]
                s = f.tracks["hold"]
                tracks.update(
                    same_prep=s + p, pooled=s + 0.5 * (p + b), opposite_prep=s + b
                )
            for name, y in tracks.items():
                saved = archive[a.name + "_" + name]
                maximum = max(maximum, np.max(abs(y - saved)))
                np.testing.assert_allclose(y, saved, rtol=0, atol=1e-8)
                count += 1
            print(a.name, len(d.t), len(tracks), maximum, flush=True)
            # Every earlier complete block is available in full at the next onset.
            if sum(b.block == a.block for b in cases) == 4:
                previous[a.block][a.cond] = a.path - a.s.p[2]
    print(
        "Validated", count, "predicted trajectories. Max abs difference (mm)", maximum
    )


if __name__ == "__main__":
    main()
