"""Projected stiffness tests on the K loading path, ORDER=2 only."""

from solid import Solid, OUT, dof, splu, np

assert dof == 8
s = Solid("K", 4, 0.55, 0.95, 24)
s.free = s.free[s.free % dof >= 2]
for i in (0, 8, 12, 14, 16, 17, 18, 19, 20):
    u = np.load(OUT / f"state-{i}.npy")
    for mode in [1, 2, -2]:
        # For four lobes, the other phase of (1,3) is related by a quarter turn.
        _, K = s.eval(u, i / 4, probe=mode)
        assert np.linalg.norm((K - K.T).data) < 1e-8 * np.linalg.norm(K.data)
        lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0)
        assert np.array_equal(lu.perm_r, lu.perm_c)
        print(i / 4, mode, np.sum(lu.U.diagonal() < 0), flush=True)
