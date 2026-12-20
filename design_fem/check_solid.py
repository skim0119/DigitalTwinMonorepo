"""Check the assembly against the axisymmetric residual and a directional derivative."""

import numpy as np
from solid import Solid, dof, PSI

for amp in (0, 0.55):
    model = Solid("K", 4, amp, 0.95, 7)
    rng = np.random.default_rng(123)
    free = model.free
    u = np.zeros(model.n)
    u[free] = rng.normal(size=len(free)) * 0.0001
    if not amp:
        u.reshape(-1, dof)[:, 2:] = 0
    f, K = model.eval(u, 3.0)
    if not amp:
        m = model.m
        ref = m.state(u.reshape(-1, dof)[:, :2].ravel(), 3 * PSI, False)[0]
        np.testing.assert_allclose(f[free % dof < 2], ref[m.free], atol=1e-10)
        assert np.max(abs(f[free % dof >= 2])) < 1e-10
    v = np.zeros_like(u)
    v[free] = rng.normal(size=len(free))
    fd = (
        model.eval(u + 1e-7 * v, 3, False)[0] - model.eval(u - 1e-7 * v, 3, False)[0]
    ) / 2e-7
    err = np.linalg.norm(fd - K @ v[free]) / np.linalg.norm(fd)
    asym = np.linalg.norm((K - K.T).data) / np.linalg.norm(K.data)
    print(amp, err, asym)
    assert err < 1e-7 and asym < 1e-7
