"""Time to a two-lap scan with unknown initial material history. Simulation only."""

import argparse
from pathlib import Path
import time
import hashlib

import jax
import jax.numpy as j
import numpy as np
import simulate as s
import loop as l
import kernel as k
import scan_motion as m
from paired_program import envelope

TRAIN, DEV, TEST = 92811, 92812, 92813
READ = 6
OUT = 20
HZ = 5
SIGMA = l.SIGMA


def inputs(seed, n):
    """One hidden bend with an unknown amount of subsequent relaxation."""
    rng = np.random.default_rng(seed)
    factors = l.perturb(rng, n)
    a = rng.integers(0, 6, n)
    v = rng.uniform(size=(n, 1))
    u = (l.SINGLE[a] * v + l.SINGLE[(a + 1) % 6] * (1 - v)) * rng.uniform(
        20, 26, (n, 1)
    )
    write = rng.integers(25, 91, n)
    wait = rng.integers(0, 46, n)
    return factors, u, write, wait


def histories(seed, n, hz, read=READ):
    @jax.jit
    @jax.vmap
    def one(f, u, d, w):
        c = l.model(f)

        def frame(x, i):
            def tick(a, st):
                t = (i * stride + a + 1) / hz - 135
                force = u * envelope(t + w + d, d)
                return k.advance(st, force, 1 / hz, c)[0]

            x = jax.lax.fori_loop(0, stride, tick, x)
            return x, (l.observe(x), m.spacing(k.kinematics(x[0], c)[2]))

        stride = hz // HZ
        st, (obs, ratio) = jax.lax.scan(frame, s.blank(), j.arange((135 + read) * HZ))
        return st, obs[-max(read, 1) * HZ :], ratio.min()

    f, u, d, w = inputs(seed, n)
    state, obs, ratio = one(f, u, d, w)
    return state, dict(
        f=f,
        u=u,
        d=d,
        w=w,
        clean=np.asarray(obs),
        rest=np.asarray(k.log(state[1])),
        ratio=np.asarray(ratio),
    )


def features(y):
    return (y / SIGMA).reshape(len(y), -1)


def fit(y, target):
    """Whitened affine minimum-MSE estimator with known sensor variance."""
    x = features(y)
    t = target.reshape(len(y), -1)
    a = x.mean(0)
    b = t.mean(0)
    z = x - a
    mat = np.linalg.solve(z.T @ z + (len(z) - 1) * np.eye(z.shape[1]), z.T @ (t - b))
    return np.vstack([mat, b - a @ mat])


def infer(y, weights):
    return (np.c_[features(y), np.ones(len(y))] @ weights).reshape(len(y), 19, 3)


def product(p):
    """Rest-product bending vector in lateral xy coordinates, degrees."""
    q = jax.vmap(lambda a: k.kinematics(k.exp(a), s.C)[0][-1])(j.asarray(p))
    return np.degrees(np.asarray(k.log(q))[:, [1, 0]]) * [-1, 1]


def allocate(x):
    """Two adjacent channels for a resultant x, normalized to 26 N total."""
    phi = np.mod(np.arctan2(x[:, 1], x[:, 0]), 2 * np.pi) * 3 / np.pi
    n = np.floor(phi).astype(int) % 6
    w = (phi - np.floor(phi)) * np.pi / 3
    u = (
        np.sin(np.pi / 3 - w)[:, None] * l.SINGLE[n]
        + np.sin(w)[:, None] * l.SINGLE[(n + 1) % 6]
    ) / s.C["tendon_gains"]
    return u * 26 / u.sum(1, keepdims=True)


MID = 2
LEAD = 20
LAPS = 40


def pulses(state, f, u, d, flow, hz, tail):
    # Padding is before the pulse in array storage only. Inactive steps
    # freeze ALL state variables (including relaxation and slip).
    cap = int(np.max(d))
    assert np.all(d == np.floor(d)) and np.min(d) >= 0
    stride = hz // HZ

    @jax.jit
    @jax.vmap
    def run(st, f, u, d, flow):
        c = l.model(f)
        c = dict(c, rate=c["rate"] * flow)

        def frame(st, i):
            def tick(a, x):
                t = (i - (cap - d) * HZ) * stride + a + 1
                return k.advance(x, u * envelope(t / hz, d), 1 / hz, c)[0]

            new = jax.lax.fori_loop(0, stride, tick, st)
            st = jax.tree.map(lambda x, y: j.where(i < (cap - d) * HZ, x, y), st, new)
            return st, (l.observe(st), m.spacing(k.kinematics(st[0], c)[2]))

        st, (obs, ratio) = jax.lax.scan(frame, st, j.arange((cap + tail) * HZ))
        return st, obs[-tail * HZ :] if tail else obs[-1:], ratio.min()

    x, y, r = run(state, f, u, d, flow)
    return x, np.asarray(y), np.asarray(r)


def commands(side, a, beta):
    # a and beta in radians. beta is the brake misalignment.
    write = allocate(np.stack([-side * np.cos(a), np.sin(a)], 1))
    v = a + beta
    brake = allocate(np.stack([side * np.cos(v), -np.sin(v)], 1))
    brake = (
        brake
        * 12.6
        / np.linalg.norm((brake * s.C["tendon_gains"]) @ m.D, axis=1, keepdims=True)
    )
    return write, brake


def ref(t, side, lead):
    a = 2 * j.pi * j.maximum(t, 0) / 20
    r = j.clip((t + lead) / 5, 0, 1)
    spread = 0.5 - 0.5 * j.cos(j.pi * j.clip((t + 6) / 6, 0, 1))
    return j.stack([side * (20 * r + 12 * spread * j.cos(a)), 12 * spread * j.sin(a)])


def task(state, f, side, noise, hz, lead=LEAD, preview=0.0, servo=None, targets=None):
    """Optional sampled demands include preview and one next sample for feedforward."""
    supplied = targets is not None
    if supplied:
        assert targets.shape == (len(side), noise.shape[1] + 1, 2)
    else:
        targets = np.zeros((len(side), 1, 2))
    stride = hz // OUT
    count = OUT // HZ

    if servo is None:
        servo = np.tile([preview, 0.6, 0.0], (len(side), 1))

    @jax.jit
    @jax.vmap
    def run(st, f, side, noise, servo, targets):
        preview, kp, boost = servo

        def demand(t):
            scale = 1 + boost / 12 * j.clip((t + 5) / 5, 0, 1)
            center = j.array([side * 20.0, 0.0])
            return center + scale * (ref(t + preview, side, lead) - center)

        c = l.model(f)

        def frame(carry, iw):
            x, u, ac = carry
            i, w = iw
            t = i / HZ - lead
            now = targets[i] if supplied else demand(t)
            following = targets[i + 1] if supplied else demand(t + 0.2)
            measured = l.observe(x)[-1] + w
            # During the last six seconds of approach and both laps change
            # proportional gain only. Retain the original integral gain.
            gain = j.where(t >= -6, kp, 0.6)
            offset = (gain - 0.6) * (now - measured[:2])
            ac1, u1 = m.feedback(measured, now, following, ac + offset, u, 0, 0)
            ac1 = ac1 - offset
            ac1 = j.clip(ac1, -5, 5)

            def sample(x, n):
                def tick(a, arg):
                    st, travel = arg
                    st, dp = k.advance(
                        st,
                        u + (u1 - u) * (n * stride + a + 1) / (stride * count),
                        1 / hz,
                        c,
                    )
                    return st, travel + j.sum(j.linalg.norm(dp, axis=1))

                x, path = jax.lax.fori_loop(0, stride, tick, (x, j.array(0.0)))
                o, ends, centers = k.kinematics(x[0], c)
                axis = k.rotate(o[-1], j.array([0.0, 0.0, -1.0]))
                return x, (ends[-1] * 1000, axis, m.spacing(centers), path)

            x, (p, v, r, dp) = jax.lax.scan(sample, x, j.arange(count))
            return (x, u1, ac1), (p, v, r.min(), dp.sum(), u1)

        init = (st, j.zeros(6), j.zeros(2))
        end, (p, v, r, dp, u) = jax.lax.scan(frame, init, (j.arange(len(noise)), noise))
        return dict(
            pos=p.reshape(-1, 3)[-OUT * LAPS :],
            axis=v.reshape(-1, 3)[-OUT * LAPS :],
            approach=r.min(),
            travel=dp[-HZ * LAPS :].sum(),
            peak=u.max(),
            final=k.log(end[0][1]),
        )

    return jax.tree.map(np.asarray, run(state, f, side, noise, servo, targets))


def metrics(data, side):
    phi = 2 * np.pi * (np.arange(OUT * LAPS) + 1) / OUT / 20
    goal = np.stack(
        [
            side[:, None] * (20 + 12 * np.cos(phi)),
            np.broadcast_to(12 * np.sin(phi), (len(side), len(phi))),
        ],
        -1,
    )
    err = np.linalg.norm(data["pos"][:, :, :2] - goal, axis=-1)
    tilt = np.degrees(np.arccos(np.clip(-data["axis"][:, :, 2], -1, 1)))
    valid = (err <= 2) & (tilt <= 15)
    return dict(
        error=err.max(1), tilt=tilt.max(1), fraction=valid.mean(1), ok=valid.all(1)
    )


def train(path, shard, n, hz):
    seed = TRAIN + shard * 100
    x, z = histories(seed, n, hz)
    rng = np.random.default_rng(seed + 903)
    side = rng.choice([-1.0, 1.0], n)
    p = product(z["rest"])
    w = np.rint(
        np.clip(60 + side * p[:, 0] * 2.1 + rng.uniform(-46, 46, n), 10, 130)
    ).astype(int)
    a = np.arctan2(
        -0.65 * p[:, 1], np.maximum(10, 26 + 0.7 * side * p[:, 0])
    ) + rng.uniform(-0.32, 0.32, n)
    b = np.rint(np.clip(13 + 0.1 * w + rng.uniform(-7, 7, n), 5, 32)).astype(int)
    beta = rng.uniform(-0.18, 0.18, n)
    uw, ub = commands(side, a, beta)
    print("initial", np.percentile(p, [0, 50, 100]), flush=True)
    mid, obs, rw = pulses(x, z["f"], uw, w, np.ones(n), hz, MID)
    end, _, rb = pulses(mid, z["f"], ub, b, np.ones(n), hz, 0)
    noise = rng.normal(size=(n, (LEAD + LAPS) * HZ, 6)) * SIGMA
    result = task(end, z["f"], side, noise, hz)
    score = metrics(result, side)
    print(
        "train",
        shard,
        score["ok"].mean(),
        np.median(score["tilt"]),
        np.median(score["error"]),
    )
    save(
        path / f"train{shard}.npz",
        **z,
        side=side,
        write=w,
        a=a,
        brake=b,
        beta=beta,
        mid=obs,
        rest2=np.asarray(k.log(mid[1])),
        ready=np.asarray(k.log(end[1])),
        rw=rw,
        rb=rb,
        trajectory=result["axis"][:, ::25],
        **score,
    )


def save(path, **data):
    np.savez(path, **data)
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--hz", type=int, default=240)
    args = ap.parse_args()
    assert args.hz % OUT == 0
    args.out.mkdir(exist_ok=True, parents=True)
    start = time.time()
    print(jax.devices())
    train(args.out, args.shard, args.n, args.hz)
    print("seconds", time.time() - start)
