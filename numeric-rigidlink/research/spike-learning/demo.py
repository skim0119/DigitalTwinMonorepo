"""Re-run the first random site and the first tip-height site."""

import numpy as np
from study import cases, sim, free
from report import col

for i, b in enumerate(cases(63017, 3)):
    if i == 1:
        continue
    a, s = zip(*(sim(b, m, 73000 + i, save=True) for m in [0, 2, 3]))
    for run, mode in zip(a, ["passive", "frozen", "learn"]):
        np.testing.assert_allclose(run[:, :, 0].sum(1), col(mode)[i])
    np.savez("build/demo%d.npz" % i, rows=a, shape=s, free=free[0], ball=b)
