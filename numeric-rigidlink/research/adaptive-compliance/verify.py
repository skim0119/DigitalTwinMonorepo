"""Regression checks on the paired dataset and the C++/Python boundary."""

import numpy as np
from study import sim, cases, DEFAULT
from report import col

sites = list(cases(63017, 128))
for i in [0, 2, 5, 127]:
    b = sites[i]
    a = sim(b, 3, 73000 + i)
    f = sim(b, 2, 73000 + i)
    np.testing.assert_array_equal(a[0], f[0])
    np.testing.assert_allclose(a[:, :, 0].sum(1), col("learn")[i])
    assert np.max(abs(a[:, :, 2])) <= 5 + 1e-10
    assert np.max(a[:, :, 0] - 0.01 * a[:, :, 1]) < 1e-12
    par = list(DEFAULT)
    par[0] = 0.0
    np.testing.assert_array_equal(f, sim(b, 3, 73000 + i, par=par))
assert not col("clear", "max_modulation").any()
assert col("learn", "turns").min() > 0.99
assert not col("remove")[:, 5:].any()
assert np.isfinite(col("learn")).all()
print(
    "Replay, frozen weights, integration bounds, clear, removal and progress checks passed."
)
