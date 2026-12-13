"""Replay actual rigid-link gauge histories through the isolated CPG/controller."""

import numpy as np
from run import lib

for i in range(6):
    d = dict(np.load(f"build/rigid{i}.npz"))
    for m, mode in [("ei", 10), ("fast", 23)]:
        state = lib.init_loop(float(d["phase"]))
        cmd = np.empty(7)
        history = []
        err = np.zeros(6)
        for k in range(-2400, 2400):
            if k >= 8 and k % 4 == 0:
                j = k // 4 - 2
                err = d[m + "g"][j] - d["template"][j] + d["noise"][j]
            lib.control(state, k, mode, err.ctypes.data, cmd.ctypes.data)
            if k >= 0:
                history.append(cmd[6])
        lib.destroy_loop(state)
        np.testing.assert_allclose(history, d[m][:, 1], atol=1e-12, rtol=0)
print("All 28,800 payout samples verified")
