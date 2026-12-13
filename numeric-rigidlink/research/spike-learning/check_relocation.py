"""Check probes, paired controls, complete insertion and the comparison solver."""

import numpy as np
from relocation import trial, sim
from relocation_stats import get, pair

sites = np.loadtxt("sites.csv", delimiter=",", skiprows=1).reshape(-1, 3, 4)
pairs = np.loadtxt("pairs.csv", delimiter=",", skiprows=1).reshape(-1, 2, 4)
for i in [0, 4, 17]:
    rows = trial(sites[i], "move", "original", 81000 + i)[0]
    ref = sim(sites[i, 0], 3, 81000 + i, n=6)
    np.testing.assert_allclose(rows[:6], ref, atol=1e-9)
for name in ["move", "three", "pair", "failure"]:
    for mode in ["passive", "original", "forget"]:
        z = np.load("build/" + name + "_" + mode + ".npz")
        truth = (
            pair(mode)[59 if name == "failure" else 0]
            if name in ("pair", "failure")
            else get(name, mode)[0]
        )
        np.testing.assert_allclose(z["loads"].sum((1, 2)), truth)
        weights = z["weights"]
        assert not weights[0].any()
        changed = np.argwhere(np.diff(weights.astype(int), axis=1))
        if len(changed):
            assert ((changed[:, 1] + 1) == 5 * changed[:, 2]).all()
        np.testing.assert_array_equal(z["nodes"][:, :, -1, :3], z["rows"][:, :, 3:6])
print("Single-contact equivalence, impulse replay, phase commits and tip data passed.")
