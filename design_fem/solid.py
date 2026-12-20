"""3D harmonic solid FEM for the complete chamber. mm, MPa, gauge psi."""

import ctypes as ct
import sys
import os
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from chamber import geometry, CASES, OUT as OLD

OUT = OLD.parent / "solid"
CASES.update(
    A=(1, -1.32, 1.8), B=(1, -1.34, 1.65), C=(1, -1.25, 2.1), D=(1, -1.27, 1.8)
)
CASES.update(E=(1, -1.33, 1.8), F=(1, -1.32, 1.85), G=(1, -1.33, 1.75))
CASES.update(H=(1, -1.30, 2.0), J=(1, -1.31, 1.95))
CASES.update(K=(1, -1.33, 2.05))
PSI = 0.006894757293
order = int(os.environ.get("ORDER", "1"))
dof = 2 + 3 * order
suffix = "" if order == 1 else str(order)
lib = ct.CDLL(str(OUT / f"harmonic{suffix}.dylib"))
lib.assemble.restype = ct.c_double
assert lib.width() == dof


def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)


class Solid:
    def __init__(self, name, mode, amp, size, nq, paired=False):
        self.m, self.loop = geometry(name, size, paired)
        m = self.m
        self.mode, self.nq = mode, nq
        self.ids = np.ascontiguousarray(m.ids[:, ::2] // 2, "i")
        self.edges = np.ascontiguousarray(m.edges, "i")
        self.G = np.ascontiguousarray(m.G[:, :, [0, 1, 4], ::2].transpose(0, 1, 3, 2))
        self.W = np.ascontiguousarray(m.W)
        self.X = np.ascontiguousarray(m.X)
        r, z = m.X.T
        _, depth, drop = CASES[name]
        t = np.clip((r - 2.82) / 8.18, 0, 1)
        mid = (
            (3.7 if paired else 10.35)
            + (r - 11.175) * drop / 8.575
            - 0.36 * np.hypot(1, drop / 8.575)
            - depth * np.sin(np.pi * t) ** 2
        )
        self.warp = amp * np.sin(np.pi * t) ** 2 * (abs(z - mid) < 0.8)
        self.free = np.flatnonzero(
            (
                (z[:, None] > 1e-7) & ((r[:, None] > 1e-7) | (np.arange(dof) == 1))
            ).ravel()
        )
        self.tip = m.tip * dof + 1
        self.n = len(r) * dof
        self.f = np.empty(self.n)
        self.K = np.empty(
            len(self.ids) * (6 * dof) ** 2 + len(self.edges) * (3 * dof) ** 2
        )
        ids = [
            (a[:, :, None] * dof + np.arange(dof)).reshape(len(a), -1)
            for a in (self.ids, self.edges)
        ]
        self.row = np.concatenate(
            [np.repeat(a, a.shape[1], axis=1).ravel() for a in ids]
        ).astype("i")
        self.col = np.concatenate(
            [np.tile(a, (1, a.shape[1])).ravel() for a in ids]
        ).astype("i")
        self.args = [
            len(self.ids),
            len(self.edges),
            mode,
            nq,
            *map(ptr, (self.ids, self.G, self.W, self.edges, self.X, self.warp)),
        ]

    def eval(self, u, p, tan=True, probe=0):
        self.f.fill(0)
        if tan:
            self.K.fill(0)
        J = getattr(self, "kernel", lib).assemble(
            *self.args,
            ptr(u),
            ct.c_double(p * PSI),
            ptr(self.f),
            ptr(self.K),
            int(tan),
            int(probe),
        )
        if J <= 0:
            raise ValueError("inversion")
        free = self.free
        if not tan:
            return self.f[free], J
        K = sp.coo_matrix(
            (self.K, (self.row, self.col)), shape=(self.n, self.n)
        ).tocsc()
        return self.f[free], K[free][:, free].tocsc()

    def cycle(self, step):
        free = self.free
        u = np.zeros(self.n)
        path = np.linspace(0, 5, round(5 / step) + 1)
        rows = []
        fields = []
        prev = u.copy()
        for i, p in enumerate(np.r_[path, path[-2::-1]]):
            old = u.copy()
            if i > 1 and i != len(path):
                u += u - prev
            prev = old
            for it in range(24):
                f, K = self.eval(u, p)
                err = np.linalg.norm(f)
                lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0)
                if err < 1e-7:
                    break
                du = lu.solve(-f)
                u[free] += du
            else:
                raise RuntimeError((p, err))
            assert np.array_equal(lu.perm_r, lu.perm_c)
            neg = np.count_nonzero(lu.U.diagonal() < 0)
            rows.append([p, u[self.tip], neg, err, u[self.tip + 2]])
            fields.append(u.reshape(-1, dof)[self.loop])
            if os.getenv("SAVE_STATES") and i <= len(path) - 1:
                assert (self.mode, order, self.nq, step) == (4, 2, 7, 0.25)
                np.save(OUT / f"state-{i}.npy", u)
            print(i, round(p, 3), round(u[self.tip], 5), neg, it, flush=True)
        return np.array(rows), np.array(fields)


if __name__ == "__main__":
    name, mode, amp, size, nq, step = sys.argv[1:]
    model = Solid(name, int(mode), float(amp), float(size), int(nq))
    print(model.n, len(model.ids), flush=True)
    rows, fields = model.cycle(float(step))
    np.savez(
        OUT / ("-".join(sys.argv[1:]) + ("_h" + suffix if suffix else "") + ".npz"),
        rows=rows,
        fields=fields,
        X=model.X[model.loop],
        warp=model.warp[model.loop],
    )
