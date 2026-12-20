"""Adjoint screening of meridional and angular changes to K."""

import ctypes as ct
import numpy as np
from scipy.sparse.linalg import splu
from solid import OUT, Solid, dof, ptr

assert dof == 8
root = OUT / "lobes"
root.mkdir(exist_ok=True)


class Lobes(Solid):
    def __init__(self, size=0.95, nq=7):
        super().__init__("K", 4, 0.55, size, nq)
        self.kernel = ct.CDLL(str(OUT / "shapes.dylib"))
        self.kernel.assemble.restype = ct.c_double
        assert self.kernel.width() == dof
        self.base = np.zeros((len(self.X), dof))
        self.base[:, 3] = self.warp
        self.warp = self.base.copy()
        self.args[-1] = ptr(self.warp)
        t = np.clip((self.X[:, 0] - 2.82) / 8.18, 0, 1)
        self.design = np.zeros((9, len(t), dof))
        for j, k in enumerate([1, 3, 6]):
            for h in range(3):
                self.design[3 * j + h, :, k] = (
                    self.base[:, 3] / 0.55 * np.cos(np.pi * h * t)
                )

    def design_at(self, c):
        self.warp[:] = self.base + np.einsum("i,ijk->jk", c, self.design)


def design_constraints(m):
    # Ensure distance between sampled upper and lower faces stays >=0.649 mm.
    from scipy.spatial import cKDTree

    r, z = m.X[m.loop].T
    start = np.where((abs(r - 2.6) < 1e-5) & (z < 12))[0][-1]
    upper = np.arange(start, start + np.where(r[start:] > 11.3)[0][0] + 1)
    end = np.where(r < 0.001)[0][0]
    lower = np.arange(r[:end].argmax() + 1, end)

    def sample(idx):
        theta = np.linspace(0, np.pi / 4, 81)
        a = m.loop[idx]
        basis = np.array([np.ones_like(theta), np.cos(4 * theta), np.cos(8 * theta)])

        def eval_z(v):
            return v[a][:, [1, 3, 6]] @ basis

        xy = np.stack(
            (r[idx, None] * np.cos(theta), r[idx, None] * np.sin(theta)), axis=2
        )
        return (
            xy.reshape(-1, 2),
            (z[idx, None] + eval_z(m.base)).ravel(),
            np.array([eval_z(v).ravel() for v in m.design]).T,
        )

    a, b, c = sample(upper)
    d, e, f = sample(lower)
    mat = cKDTree(a).sparse_distance_matrix(cKDTree(d), 0.649, output_type="coo_matrix")
    margin = b[mat.row] - e[mat.col] - np.sqrt(0.649**2 - mat.data**2)
    return f[mat.col] - c[mat.row], margin


def optimize(local=False):
    from scipy.optimize import linprog

    m = Lobes()
    data = np.load(root / ("local.npy" if local else "sensitivity.npy"))
    center = np.load(root / "opt0.07.npy") if local else np.zeros(9)
    data[:, 1] -= data[:, 2:] @ center
    target = 4.725 if local else data[-1, 1] + 0.02
    A, b = design_constraints(m)
    errors = data[:, 1:] - data[:, 0, None] / 5 * data[-1, 1:]
    g = np.vstack([errors, -errors])
    for limit in [0.035, 0.065] if local else [0.04, 0.07, 0.10, 0.14]:
        ids = np.array([], dtype=int)
        for _ in range(50):
            ineq = np.vstack(
                [
                    np.c_[g[:, 1:], -np.ones(len(g))],
                    np.r_[-data[-1, 2:], 0],
                    np.c_[A[ids], np.zeros(len(ids))],
                ]
            )
            sol = linprog(
                np.r_[np.zeros(9), 1],
                ineq,
                np.r_[-g[:, 0], data[-1, 1] - target, b[ids]],
                bounds=[(v - limit, v + limit) for v in center] + [(0, None)],
            )
            if not sol.success:
                break
            violation = A @ sol.x[:-1] - b
            if max(violation) < 1e-6:
                break
            worst = np.argpartition(violation, -20)[-20:]
            ids = np.unique(np.r_[ids, worst])
        print(limit, sol.message, sol.x, flush=True)
        if not sol.success or max(violation) >= 1e-6:
            raise RuntimeError(sol.message)
        label = "ref" if local else "opt"
        np.save(root / f"{label}{limit}.npy", sol.x[:-1])


def sensitivity(local=False):
    m = Lobes()
    c = np.load(root / "opt0.07.npy") if local else np.zeros(9)
    data = []
    u = np.zeros(m.n)
    prev = u.copy()
    for i in range(1, 21):
        if local:
            u, prev = 2 * u - prev, u.copy()
        else:
            u = np.load(OUT / f"state-{i}.npy")
        m.design_at(c)
        for it in range(12):
            f, K = m.eval(u, i / 4)
            lu = splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0)
            if np.linalg.norm(f) < 1e-7:
                break
            u[m.free] -= lu.solve(f)
        else:
            raise RuntimeError(i)
        adj = lu.solve((m.free == m.tip).astype(float), "T")
        row = [i / 4, u[m.tip]]
        for v in np.eye(9) * 1e-5:
            m.design_at(c + v)
            row.append(-adj @ (m.eval(u, i / 4, False)[0] - f) / 1e-5)
        print(i, row[1], flush=True)
        data.append(row)
    np.save(root / ("local.npy" if local else "sensitivity.npy"), data)


def run(name):
    m = Lobes()
    c = np.load(root / (name + ".npy"))
    m.design_at(c)
    rows, fields = m.cycle(0.25)
    np.savez(
        root / (name + ".npz"),
        rows=rows,
        fields=fields,
        X=m.X[m.loop],
        warp=m.warp[m.loop],
        coeff=c,
    )


if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["screen", "refine", "run"])
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    if os.getenv("SAVE_STATES"):
        parser.error("Unset SAVE_STATES to preserve the K reference states")
    if args.task == "run":
        for name in args.cases or ["opt0.1", "ref0.035"]:
            run(name)
    else:
        local = args.task == "refine"
        sensitivity(local)
        optimize(local)
