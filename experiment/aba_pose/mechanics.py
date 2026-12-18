import numpy as np, ctypes as c
from pathlib import Path

root = Path(__file__).parent
db = dict(np.load(root / "models.npz"))
import os

lib = c.CDLL(os.environ.get("ABA_SOLVER", str(root.resolve() / "state.so")))
P = c.c_void_p
I = c.c_int
D = c.c_double
lib.init.argtypes = [P, P]
lib.step.argtypes = [P, P, P, P, D, I, D, P, P, P]
lib.preview.argtypes = [P, P, P, P, D, I, D, P, I, P]
for fn in (lib.init, lib.step, lib.preview):
    fn.restype = None
assert (
    lib.model_size() == db["VFP0"].nbytes and lib.settings_size() == db["VFP1"].nbytes
)


def ptr(a):
    assert a.dtype == np.float64 and a.flags.c_contiguous
    return a.ctypes.data


def inv(q):
    return q * np.array([-1, -1, -1, 1])


def mul(a, b):
    x, y = a[..., :3], b[..., :3]
    w, v = a[..., 3:], b[..., 3:]
    return np.concatenate(
        [w * y + v * x + np.cross(x, y), w * v - (x * y).sum(-1, keepdims=True)], -1
    )


def rotate(q, x):
    v = q[..., :3]
    u = 2 * np.cross(v, x)
    return x + q[..., 3:] * u + np.cross(v, u)


def angle(a, b):
    return 2 * np.arccos(np.clip(abs((a * b).sum(-1)), 0, 1))


class Twin:
    def __init__(self, law="VFP", tau=0.55, rate=240, initial=None):
        self.a = db["init"] if initial is None else initial
        self.m = db[law + "0"].copy()
        self.p = db[law + "1"].copy()
        self.st = np.zeros(lib.statebytes() // 8)
        self.tau = tau
        self.rate = rate
        assert self.st.nbytes == lib.statebytes() and self.a.size == 92
        lib.init(ptr(self.st), ptr(self.a))
        self.args = [ptr(self.m), ptr(self.a), ptr(self.p), ptr(self.st)]
        self.y = np.empty(199)
        self.update(np.full(6, 0.1), 0.0)

    def update(self, u, dt, loads=None):
        assert u.shape == (6,) and (loads is None or loads.shape == (6,))
        lib.step(
            *self.args,
            dt,
            round(dt * self.rate) if dt == 0 else max(1, round(dt * self.rate)),
            self.tau,
            ptr(u),
            None if loads is None else ptr(loads),
            ptr(self.y),
        )
        return self.y.copy()

    def predict(self, u, h):
        assert u.ndim == 2 and u.shape[1] == 6
        y = np.empty((len(u), 7))
        lib.preview(*self.args, h, round(h * 72), self.tau, ptr(u), len(u), ptr(y))
        return y


def markers(y):
    b = y[14:21]
    return np.vstack(
        [np.r_[b[:3] + rotate(b[3:], local), b[3:]], y[140:154].reshape(2, 7)]
    )


start = Twin().y
local = rotate(inv(start[17:21]), db["l1"] - start[14:17])
home = start[147:154].copy()


def target(t, period=36.0, rad=100.0, tilt=1.13):
    a = np.pi * np.clip(t / period, 0, 7)
    phi = a + np.pi / 3 * (t >= 5 * period)
    x, y = rad * np.sin(3 * a) * np.array([np.cos(phi), np.sin(phi)])
    r = np.hypot(x, y)
    v = (
        np.array([0.20, 0.56, 0.13])
        + np.array([y, -x, 0.11 * x + 0.27 * y]) * tilt / 100
    )
    th = np.linalg.norm(v)
    return np.r_[
        [x, y, -258 + 0.0031 * r * r],
        mul(np.r_[v * np.sinc(th / 2 / np.pi) / 2, np.cos(th / 2)], home[3:]),
    ]


class Policy:
    def __init__(
        self, mode="bank", weight=42.0, h=1.0, gain=0.72, law="VFP", limit=1.55
    ):
        self.mode = mode
        self.weight = weight
        self.h = h
        self.gain = gain
        self.limit = limit
        self.u = np.full(6, 0.1)
        self.bank = [Twin(law) for i in range(6 if mode == "bank" else 1)]
        self.logw = np.zeros(len(self.bank))
        self.idx = 0
        self.rng = np.random.default_rng(233)

    def observe(self, load, z, dt):
        assert np.isfinite(z).all() and np.isfinite(load).all()
        for i, b in enumerate(self.bank):
            b.update(self.u, dt, load)
            mz = markers(b.y)
            cost = np.sum(((mz[:, :3] - z[:, :3]) / [6, 6, 6]) ** 2) + np.sum(
                (angle(mz[1:, 3:], z[1:, 3:]) / 0.11) ** 2
            )
            self.logw[i] = 0.992 * self.logw[i] - 0.5 * cost
        self.idx = int(self.logw.argmax())

    def command(self, z, goal, dt):
        b = self.bank[self.idx]
        u = self.u
        offset = z[-1, :3] - b.y[147:150]
        dq = mul(z[-1, 3:], inv(b.y[150:154]))
        dq *= np.sign(dq[-1])
        dq = self.gain * dq + (1 - self.gain) * np.array([0, 0, 0, 1])
        dq /= np.linalg.norm(dq)
        eye = np.eye(6)

        def score(X):
            X = np.ascontiguousarray(X.clip(0.1, self.limit))
            X = 0.1 + (X - 0.1) * np.minimum(
                1, 2.45 / (X - 0.1).sum(1, keepdims=True).clip(1e-8)
            )
            y = b.predict(X, self.h)
            err = y[:, :3] + self.gain * offset - goal[:3]
            loss = (
                (err**2).sum(1)
                + (self.weight * angle(mul(dq, y[:, 3:]), goal[3:])) ** 2
                + 22 * ((X - u) ** 2).sum(1)
                + 200 * ((X - 0.1) ** 2).sum(1)
            )
            return X[loss.argmin()]

        d = 0.5 * self.h
        best = score(
            np.vstack(
                [
                    u,
                    u + eye * d,
                    u - eye * d,
                    u - d,
                    u + self.rng.uniform(-d, d, (22, 6)),
                    u + self.rng.uniform(-d, 0.25 * d, (12, 6)),
                ]
            )
        )
        best = score(
            np.vstack([best, best + eye * d * 0.48, best - eye * d * 0.48]).clip(
                u - d, u + d
            )
        )
        self.u = best.clip(u - dt * 0.5, u + dt * 0.5)
        return self.u
