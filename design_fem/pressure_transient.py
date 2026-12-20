"""Full-length nonlinear pressure dynamics using the existing D20 material."""

import ctypes as ct
import sys
import numpy as np
import scipy.sparse as sp
from skfem import MeshTri, ElementTriP2, Basis, BilinearForm, asm
from shapely.geometry import Polygon
from tapered_mesh import OUT, make, vm

size = float(sys.argv[1])
m = make(size)
X = m.X
print(len(X), len(m.t), flush=True)
rho = 1.2e-9
psi = 0.006894757293
nd = X.size
# axisymmetric mass in N, mm, s, per radian
B = Basis(MeshTri(X[: m.t.max() + 1].T, m.t.T.copy()), ElementTriP2(), intorder=5)
assert np.allclose(X, B.doflocs.T)


@BilinearForm
def mfun(u, v, w):
    return u * v * w.x[0] * rho


M = sp.kron(asm(mfun, B), sp.eye(2), format="csr")
free = np.zeros(nd, bool)
free[m.free] = True
fixed = np.where(~free)[0]
ids = m.ids.astype("i")
bd = (m.edges[:, :, None] * 2 + np.array([0, 1])).reshape(-1, 6).astype("i")


def key(ids):
    i = ids[:, :, None].astype(np.int64)
    j = ids[:, None, :].astype(np.int64)
    return np.where((i >= j) & free[i] & free[j], j * nd + i, -1).ravel()


z = key(ids)
w = key(bd)
allkeys = np.unique(np.r_[z, np.int64(nd + 1) * fixed])[1:]
row = (allkeys % nd).astype("i")
col = (allkeys // nd).astype("i")


def at(k):
    a = np.searchsorted(allkeys, k)
    a[k < 0] = -1
    assert np.all(allkeys[a[k >= 0]] == k[k >= 0])
    return a.astype("i")


iz = at(z)
iw = at(w)
Ptr = np.searchsorted(col, np.arange(nd + 1)).astype("l")

hold = (~free[row]).astype(float)
mv = M[row, col].A1.copy()
mv[~free[row]] = 0.0
G = np.ascontiguousarray(m.G)
W = np.ascontiguousarray(m.W)
x0 = X.ravel().copy()
lib = ct.CDLL(str(OUT / "native.dylib"))


def ptr(a):
    return ct.c_void_p(a.ctypes.data)


inputs = (len(ids), len(bd), *map(ptr, (ids, iz, G, W, bd, iw, x0)))
mu, la = ct.c_double(m.mu), ct.c_double(m.la)
f = np.empty(nd)
K = np.empty(len(row))
out = np.zeros(5)


def evaluate(u, p, tan=0):
    f.fill(0.0)
    if tan:
        K.fill(0.0)
    if lib.build(
        *inputs, ptr(u), ct.c_double(p * psi), mu, la, ptr(f), ptr(K), ptr(out), tan
    ):
        raise ValueError("inverted")
    f[fixed] = 0.0


u0 = np.zeros(nd)
evaluate(u0, 0.0, 1)
kv = K.copy()
kl = sp.csc_matrix((kv, row, Ptr), (nd, nd))
K0 = (kl + kl.T - sp.diags(kl.diagonal())).tocsr()


def factor(val):
    if lib.factor(nd, ptr(Ptr), ptr(row), ptr(val)):
        raise ValueError("factor")


def solve(rhs):
    lib.solve(ptr(rhs))


# Backward Euler with Rayleigh damping.
u = u0.copy()
v = u.copy()
t = 0.0
dt = float(sys.argv[2])
h = dt
frames = []
stresses = []
stats = []


def pressure(t):
    return 5 * np.clip(min(t, 0.72 - t) / 0.25, 0, 1)


def save():
    field = vm(m, u)
    assert Polygon((X + u.reshape(-1, 2))[m.loop]).is_valid
    stats.append(
        [t, pressure(t), u[2 * m.tip + 1], field.max(), np.percentile(field, 99)]
    )
    frames.append(u.copy())
    stresses.append(field.mean(1))
    if len(stats) % 10 == 1:
        print(*stats[-1], flush=True)


save()
damp = 18 * M + 0.0002 * K0
cv = 18 * mv + 0.0002 * kv
for end in np.arange(1, 101) * 0.01:
    while end - t > 1e-9:
        h = min(h, end - t)
        y = u + h * v
        try:
            for it in range(18):
                evaluate(y, pressure(t + h), 0)
                vel = (y - u) / h
                r = f + M @ ((vel - v) / h) + damp @ vel
                r[fixed] = 0
                if np.linalg.norm(r) < 2e-7:
                    break
                if it % 3 == 0:
                    evaluate(y, pressure(t + h), 1)
                    factor(K + mv / h**2 + cv / h + hold)
                solve(r)
                y -= r
            else:
                raise ValueError("convergence")
        except ValueError:
            h *= 0.5
            if h < 1e-5:
                raise
            continue
        t += h
        v = vel.copy()
        u = y
        h = min(dt, 2 * h)
    save()
np.savez(
    OUT / f"pressure-{size}-{dt}.npz",
    X=X,
    T=m.t,
    loop=m.loop,
    stats=stats,
    vm=stresses,
    U=np.array(frames).reshape(len(frames), -1, 2),
)
