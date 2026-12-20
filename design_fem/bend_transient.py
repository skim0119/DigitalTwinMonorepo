"""First circumferential harmonic elasticity condensed onto planar finite rotations."""

import sys
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.integrate import solve_ivp
from shapely.geometry import Polygon
from direct_stack import CELLS, guide, LENGTH, ANGLE, taper
from tapered_mesh import make, OUT, joint

centers = np.array([c.station for c in CELLS])
pivot = np.array([centers[0] / 2] + [joint(a, b) for a, b in zip(CELLS, CELLS[1:])])
N = len(CELLS)
half = np.array([c.half for c in CELLS])
L = np.tril(np.ones((N, N)))


def compliance(m):
    # U*cos(phi), V*cos(phi), W*sin(phi) in radial, axial, azimuthal directions.
    r, z = m.X.T
    n = len(r)
    el = m.ids[:, ::2] // 2

    def op(G):
        return sp.csr_matrix(
            (
                G.ravel(),
                np.broadcast_to(el[:, None, :], G.shape).ravel().astype("i"),
                np.arange(G.size // 6 + 1, dtype="i") * 6,
            ),
            shape=(G.size // 6, n),
        )

    a, b, c = [op(m.G[:, :, k, ::2]) for k in (0, 1, 4)]
    o = sp.csr_matrix(a.shape)

    # r-theta engineering shear = W,r - (U+W)/r.
    B = sp.bmat(
        [[a, o, o], [o, b, o], [c, o, c], [b, a, o], [-c, o, a - c], [o, -c, b]],
        format="csr",
    )
    w = m.W.ravel()
    E = np.diag([2, 2, 2, 1, 1, 1]) * m.mu
    E[:3, :3] += m.la
    K = (B.T @ sp.kron(E, sp.diags(w * np.pi), format="csr") @ B).tocsr()
    # Each drum is constrained at its central band. Adjacent drums are connected
    # by the full deformable pair of faces and hollow waist.
    fixed = z < 1e-7
    for cell in CELLS:
        fixed |= (abs(z - cell.station) < 0.33 * cell.half) & (r > cell.cavity - 0.001)
    free = np.flatnonzero(~fixed)
    axis = free[r[free] < 1e-6]
    ordinary = free[r[free] >= 1e-6]
    ix = np.r_[free, n + ordinary, 2 * n + ordinary]
    P = sp.coo_matrix(
        (
            np.r_[np.ones(len(ix)), -np.ones(len(axis))],
            (
                np.r_[ix, 2 * n + axis],
                np.r_[np.arange(len(ix)), np.searchsorted(free, axis)],
            ),
        ),
        shape=(3 * n, len(ix)),
    ).tocsr()
    # Infinitesimal rigid rotations of the part distal to each waist.
    A = np.maximum(z[:, None] - pivot, 0)
    H = np.vstack([A, -r[:, None] * (z[:, None] > pivot), -A])
    H[~np.tile(fixed, 3)] = 0
    lu = splu((P.T @ K @ P).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0)
    shape = H - P @ lu.solve(P.T @ (K @ H))
    strains = (B @ shape).reshape(6, len(w), N)
    stiffness = shape.T @ (K @ shape)
    print("rotational stiffness", stiffness.diagonal().round(2), flush=True)
    assert np.linalg.eigvalsh(stiffness).min() > 0
    return shape.reshape(3, n, N), strains, stiffness


def inertia(m):
    # Lump the mass and rotary inertia of each station at its drum.
    x = m.X[m.t].mean(1)
    ix = np.searchsorted(pivot[1:], x[:, 1])
    mass = m.W.sum(1) * 2 * np.pi * 1.2e-9
    return np.bincount(ix, mass), np.bincount(
        ix, mass * ((x[:, 1] - centers[ix]) ** 2 + 0.5 * x[:, 0] ** 2)
    )


def axial(q, z):
    # Absolute heading of each rigid span. Coordinates are in the bending plane.
    a = L @ q
    e = np.c_[np.cos(a), np.sin(a)]
    lens = np.clip(z[:, None] - pivot, 0, np.diff(np.r_[pivot, LENGTH]))
    return np.c_[np.minimum(z, pivot[0]), np.zeros(len(z))] + lens @ e


def dynamics(q, v, mass, rot):
    a = L @ q
    w = L @ v
    e = np.c_[np.cos(a), np.sin(a)]
    lengths = np.clip(centers[:, None] - pivot, 0, np.diff(np.r_[pivot, LENGTH]))
    Jx = -(lengths * e[:, 1]) @ L
    Jy = (lengths * e[:, 0]) @ L
    M = (
        Jx.T @ (mass[:, None] * Jx)
        + Jy.T @ (mass[:, None] * Jy)
        + L.T @ (rot[:, None] * L)
    )
    inertia_force = Jx.T @ (mass * (lengths @ (e[:, 0] * w**2))) + Jy.T @ (
        mass * (lengths @ (e[:, 1] * w**2))
    )
    return M, inertia_force


def moment(q):
    # One taut, frictionless tendon. Only free lengths vary with joint angle.
    z1 = np.r_[0, (centers + half)[:-1]]
    z2 = centers - half
    r1, r2 = guide(z1)[0], guide(z2)[0]
    a, b = pivot - z1, z2 - pivot
    c, s = np.cos(q), np.sin(q)
    x = a + b * c - r2 * s
    y = b * s + r2 * c - r1
    return (x * (b * s + r2 * c) - y * (b * c - r2 * s)) / np.hypot(x, y)


def rims(q):
    a = L @ q
    origin = axial(q, centers)
    polys = []
    for i, h in enumerate(half):
        x = np.array([-h, h, h, -h])
        y = taper(centers[i] + x) * np.array([1, 1, -1, -1])
        c, s = np.cos(a[i]), np.sin(a[i])
        polys.append(Polygon(origin[i] + np.c_[x * c - y * s, x * s + y * c]))
    return polys


def contact(q):
    if max(abs(q)) >= ANGLE:
        return "joint limit"
    p = rims(q)
    for i, b in enumerate(p):
        for j in range(i):
            if b.intersects(p[j]):
                return f"rims {j + 1} and {i + 1}"
    return ""


def solve(size):
    m = make(size)
    shape, strains, K = compliance(m)
    mass, rot = inertia(m)
    # Prescribe a monotonic tension ramp, stopping before first rim contact.
    rate = 0.40

    def rhs(t, state):
        q, v = state[:N], state[N:]
        M, g = dynamics(q, v, mass, rot)
        return np.r_[
            v,
            np.linalg.solve(
                M, g + rate * t * moment(q) - K @ (q + 0.006 * v) - 12 * M @ v
            ),
        ]

    def stop(t, state):
        return ANGLE - max(abs(state[:N]))

    stop.terminal = True
    sol = solve_ivp(
        rhs,
        (0, 4),
        np.zeros(2 * N),
        method="Radau",
        events=stop,
        rtol=1e-6,
        atol=1e-8,
        dense_output=True,
    )
    assert sol.success
    print("time", sol.t[-1], "heading", np.rad2deg(sum(sol.y[:N, -1])), flush=True)
    hi = sol.t[-1]
    lo = 0.0
    reason = "joint limit" if len(sol.t_events[0]) else "ramp end"
    for t in np.linspace(0, hi, 301)[1:]:
        test = contact(sol.sol(t)[:N])
        if test:
            reason = test
            hi = t
            break
        lo = t
    for _ in range(18):
        t = (lo + hi) / 2
        if contact(sol.sol(t)[:N]):
            hi = t
        else:
            lo = t
    t = np.linspace(0, lo, 91)
    qs = sol.sol(t)[:N].T
    print(
        "stop",
        reason,
        lo,
        "T",
        rate * lo,
        "deg",
        np.rad2deg(qs[-1].sum()),
        "joints",
        np.rad2deg(qs[-1]),
        flush=True,
    )
    S = strains.reshape(6, -1, 3, N)
    vm = []
    shear = []
    for q in qs:
        xx, yy, zz, xy, xt, yt = np.einsum("ijkl,l->ijk", S, q)
        shear.append((m.mu * np.sqrt(3 * (xt**2 + yt**2))).mean(1))
        vm.append(
            (
                m.mu
                * np.sqrt(
                    2 * ((xx - yy) ** 2 + (xx - zz) ** 2 + (yy - zz) ** 2) + 3 * xy**2
                )
            ).mean(1)
        )
    print("peak vm", np.max(vm), "p99", np.percentile(vm[-1], 99), flush=True)
    np.savez(
        OUT / f"bend-{size}.npz",
        X=m.X,
        T=m.t,
        loop=m.loop,
        shape=shape,
        shear=shear,
        vm=vm,
        q=qs,
        time=t,
        tension=t * rate,
        stop=reason,
    )


if __name__ == "__main__":
    solve(float(sys.argv[1]))
