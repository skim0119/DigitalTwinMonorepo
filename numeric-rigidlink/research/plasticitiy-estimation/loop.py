"""Receding pulse control on the previous six-tendon model. Simulation only."""

import sys
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
import kernel as k
import simulate as s
from tendon import pulse

N = 48
H = 4
ORDER = np.asarray(s.PARAMS["tendon_order"])
SINGLE = np.eye(6)[ORDER]
PAIR = (SINGLE + np.roll(SINGLE, -1, axis=0)) / 2
ACT = np.concatenate(
    [
        np.zeros((1, 6)),
        *[v * SINGLE for v in (17, 21, 26, 33, 40)],
        *[v * PAIR for v in (24, 32, 40)],
    ]
)
WRITE = 20
WAIT = 60
NOM = np.ones(5)
MARKERS = j.asarray([2, 10, 19])
SIGMA = np.r_[np.full(3, 0.5), np.full(3, np.radians(0.25))]


def model(f):
    c = s.parameters(*f[:4])
    c["inv_tau"] = c["inv_tau"] / f[4]
    return c


def histories(rng, n):
    site = rng.integers(0, 6, n)
    w = rng.uniform(size=(n, 1))
    return (w * SINGLE[site] + (1 - w) * SINGLE[(site + 1) % 6]) * rng.uniform(
        24, 40, (n, 1)
    )


def perturb(rng, n):
    a = np.array([0.05, 0.1, 0.04, 0.15, 0.1])
    return 1 + rng.uniform(-1, 1, (n, 5)) * a


def observe(state):
    orient, ends, _ = k.kinematics(state[0], s.C)
    return j.concatenate((1000 * ends[MARKERS], k.log(orient[MARKERS])), axis=-1)


def advance(state, c, u):
    # Initial release transient is included in the actual plastic path.
    state, travel, peak = pulse(state, c, u, WRITE, 0)
    loaded = k.log(state[0])
    p = k.log(state[1])

    def sample(st, _):
        nxt, drho, radius = pulse(st, c, j.zeros(6), 0, 1)
        return nxt, (observe(nxt), drho, radius)

    state, (poses, path, r) = jax.lax.scan(sample, state, None, length=WAIT)
    return state, dict(
        poses=poses,
        travel=travel + path.sum(0),
        peak=j.maximum(peak, r.max(0)),
        loaded=loaded,
        at_drop=p,
        rest=k.log(state[1]),
        q=k.log(state[0]),
        z=state[3],
    )


@jax.jit
@jax.vmap
def play(state, f, u):
    return advance(state, model(f), u)


@jax.jit
@jax.vmap
def start(spec, f, u, fixture):
    c = model(f)

    def clamped():
        state = s.fixture(spec, c)
        (state, travel, _), obs = s.rollout(state, j.zeros((WAIT * s.HZ, 6)), c)
        return state, dict(
            poses=obs[4::5],
            travel=travel,
            peak=j.zeros(19),
            loaded=j.zeros((19, 3)),
            at_drop=k.log(state[1]),
            rest=k.log(state[1]),
            q=k.log(state[0]),
            z=state[3],
        )

    return jax.lax.cond(fixture, clamped, lambda: advance(s.blank(), c, u))


@jax.jit
@jax.vmap
def relax(state, f):
    c = model(f)

    def sample(st, _):
        nxt, travel, _ = pulse(st, c, j.zeros(6), 0, 10)
        return nxt, (observe(nxt), travel)

    st, (poses, d) = jax.lax.scan(sample, state, None, length=18)
    return dict(poses=poses, rest=k.log(st[1]), travel=d.sum(0), q=k.log(st[0]))


def vec(p):
    return np.asarray(p).reshape(len(p), -1)


def rms(p):
    return np.sqrt(np.mean(np.sum(np.degrees(np.asarray(p)) ** 2, axis=-1)))


def stats(d):
    return [round(rms(d[k]), 4) for k in ("rest", "q")]


def train(root):
    rng = np.random.default_rng(3981)
    n = 768
    spec = s.experiments(777)[0][:n]
    f = perturb(rng, n)
    f[: n // 2] = 1
    fixture = rng.random(n) < 0.25
    u = histories(rng, n)
    state, row = start(spec, f, u, fixture)
    for i in range(4):
        if i:
            u = ACT[rng.integers(0, len(ACT), n)]
            state, row = play(state, f, u)
        out = jax.device_get(row)
        print("train", i, stats(out), flush=True)
        np.savez_compressed(root / f"tc-train{i}.npz", u=u, f=f, fixture=fixture, **out)


@jax.jit
@jax.vmap
def choices(state, f, target):
    c = model(f)

    def test(u):
        nxt, _, _ = pulse(state, c, u, WRITE, 5)
        return j.sum((k.log(nxt[1]) - target) ** 2)

    return jax.vmap(test)(j.asarray(ACT))


def initial(n=N, seed=521):
    rng = np.random.default_rng(seed)
    return s.experiments(449)[0][768 : 768 + n], histories(rng, n), perturb(rng, n)


def batch_start(spec, u, f, clamp):
    return start(spec, f, u, clamp)


def run_oracle(root):
    spec, u, _ = initial()
    n = 2 * N
    f = np.tile(NOM, (n, 1))
    state, row = batch_start(
        np.tile(spec, (2, 1)), np.tile(u, (2, 1)), f, np.arange(n) < N
    )
    targets = np.zeros((n, 19, 3))
    data = []
    print("starting", stats(row), flush=True)
    for i in range(H):
        tic = time.time()
        cost = np.asarray(choices(state, f, targets))
        ids = cost.argmin(1)
        data.append(dict(**jax.device_get(row), cost=cost, ids=ids))
        state, row = play(state, f, ACT[ids])
        print(
            i,
            stats(row),
            stats({k: v[:N] for k, v in row.items()}),
            stats({k: v[N:] for k, v in row.items()}),
            "idle",
            sum(ids == 0),
            time.time() - tic,
            flush=True,
        )
    last = jax.device_get(relax(state, f))
    save(root / "tc-oracle.npz", data, row, last)


def save(path, data, row, last, **extra):
    arrays = {k: np.stack([v[k] for v in data] + [row[k]]) for k in row}
    for key in data[0]:
        if key not in row:
            arrays[key] = np.stackey([v[key] for v in data])
    arrays.update({"final_" + k: v for k, v in last.items()})
    np.savez_compressed(path, **arrays, **extra)


if __name__ == "__main__":
    {"oracle": run_oracle, "train": train}[sys.argv[1]](Path(sys.argv[2]))
