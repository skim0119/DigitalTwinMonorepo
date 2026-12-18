"""Same straight geometry, antipodal plastic references. Simulation only."""

from pathlib import Path
import argparse
import time

import jax
import jax.numpy as j
import numpy as np

import quick_scan as q
from quick_scan import k, l, s, HZ, READ, MID, LAPS, LEAD, SIGMA

TRAIN = 74231
TEST = 74300


def draw(seed, n):
    rng = np.random.default_rng(seed)
    f = l.perturb(rng, n)
    # Center and width are in joint coordinates (zero based). Last columns
    # describe a small, independent, final fixture excursion.
    spec = rng.uniform(
        [0, 30, 14.5, 1.8, -0.09, 0, 6, 0.0],
        [2 * np.pi, 36, 17.5, 2.7, 0.09, 2 * np.pi, 9, 0.45],
        (n, 8),
    )
    return f, spec


def fixture(f, spec, hz, polarity, recent):
    """Build one reference by clamping. Reverse only the transverse reference
    in the second copy. Both are held straight and branch-relaxed before
    any optional, shared final subyield excursion."""
    c = l.model(f)
    phi, peak, mu, width, tau, psi, amp, wait = spec
    idx = j.arange(19) - mu

    def profile(angle, height, twist):
        a = angle + twist * idx
        mag = j.deg2rad(height) * j.exp(-0.5 * (idx / width) ** 2)
        return mag[:, None] * j.stack([j.cos(a), j.sin(a), j.zeros_like(a)], axis=-1)

    top = profile(phi, peak, tau)
    last = profile(psi, amp, 0.0)

    def hold(i, x):
        t = (i + 1) / hz
        ramp = j.clip(j.minimum(t, 72.0 - t) / 3, 0, 1)
        return k.advance(x, j.zeros(6), 1 / hz, c, prescribed=k.exp(top * ramp))[0]

    st = jax.lax.fori_loop(0, 72 * hz, hold, s.blank())
    p = k.log(st[1]) * j.array([polarity, polarity, 1.0])
    # Exact relaxed limit while clamped. Residual set must lie below yield.
    st = (st[0], k.exp(p), -p, j.zeros_like(st[3]), st[4], *s.blank()[5:])

    def disturb(i, x):
        t = (i + 1) / hz
        ramp = j.clip(j.minimum(t, 3.0 - wait - t) / 0.55, 0, 1)
        return k.advance(
            x, j.zeros(6), 1 / hz, c, prescribed=k.exp(last * ramp * recent)
        )[0]

    st = jax.lax.fori_loop(0, 3 * hz, disturb, st)
    st = (*st[:-1], j.zeros_like(st[-1]))
    lower = c["yield_angle"][:, 0] * (1 - c["bend_yield_spread"])
    return st, p, j.max(j.linalg.norm(p[:, :2], axis=1) / lower)


def starts(f, spec, hz, sign, recent, read=READ):
    @jax.jit
    @jax.vmap
    def run(f, spec, sgn, r):
        st, p, ratio = fixture(f, spec, hz, sgn, r)
        c = l.model(f)
        stride = hz // HZ

        def step(st, _):
            st = jax.lax.fori_loop(
                0, stride, lambda i, x: k.advance(x, j.zeros(6), 1 / hz, c)[0], st
            )
            return st, (l.observe(st), q.m.spacing(k.kinematics(st[0], c)[2]))

        x, (obs, sep) = jax.lax.scan(step, st, None, length=read * HZ)
        return x, dict(
            initial=st[0],
            p0=k.log(st[1]),
            strain=st[2],
            z0=st[3],
            soft=st[4],
            before=p,
            util=ratio,
            at_zero=l.observe(st),
            clean=obs,
            rest=k.log(x[1]),
            space=sep.min(),
        )

    x, z = run(f, spec, sign, recent)
    z = jax.tree.map(np.asarray, z)
    assert np.all(z["initial"] == s.IDENTITY) and z["util"].max() < 1
    assert np.allclose(z["before"], z["p0"], atol=1e-10)
    assert np.allclose(z["p0"], z["rest"], atol=1e-10)
    return x, z


def servo(n):
    return np.tile([0.13, 0.38, 0.0], (n, 1))


def forecast(st, f, hz):
    """Labels for predicting a future observation directly, without P."""

    @jax.jit
    @jax.vmap
    def run(st, f):
        c = l.model(f)

        def step(i, x):
            return k.advance(x, j.zeros(6), 1 / hz, c)[0]

        x = jax.lax.fori_loop(0, 60 * hz, step, st)
        return l.observe(x)[-1]

    return np.asarray(run(st, f))


def bank(folder, shard, n, hz):
    seed = TRAIN + shard
    rng = np.random.default_rng(seed + 100)
    f, spec = draw(seed, n)
    recent = rng.integers(0, 2, n)
    x, z = starts(f, spec, hz, np.ones(n), recent)
    print(
        "bend",
        np.percentile(
            np.linalg.norm(q.product(z["rest"]), axis=1), [0, 25, 50, 75, 100]
        ),
        flush=True,
    )
    # No label dependence in exploratory actions.
    side = rng.choice([-1.0, 1.0], n)
    w = rng.integers(10, 101, n)
    a = rng.uniform(-0.55, 0.55, n)
    b = rng.integers(6, 33, n)
    beta = rng.uniform(-0.19, 0.19, n)
    u, v = q.commands(side, a, beta)
    mid, y, rw = q.pulses(x, f, u, w, np.ones(n), hz, MID)
    end, _, rb = q.pulses(mid, f, v, b, np.ones(n), hz, 0)
    noise = rng.normal(size=(n, (LEAD + LAPS) * HZ, 6)) * SIGMA
    ans = q.task(end, f, side, noise, hz, servo=servo(n))
    print("rollouts", q.metrics(ans, side)["ok"].sum(), flush=True)
    # Two counterfactual forecasts from the exact same pre/post states.
    future = forecast(
        jax.tree.map(lambda x, y: j.concatenate([x, y]), x, mid), np.tile(f, (2, 1)), hz
    )
    q.save(
        folder / f"bank{shard}.npz",
        **z,
        spec=spec,
        f=f,
        recent=recent,
        side=side,
        write=w,
        a=a,
        brake=b,
        beta=beta,
        mid=y,
        rest2=np.asarray(k.log(mid[1])),
        future=future[:n],
        future2=future[n:],
        trajectory=ans["axis"][:, ::25],
        rw=rw,
        rb=rb,
        score=q.metrics(ans, side)["ok"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("shard", type=int)
    parser.add_argument("--n", type=int, default=1024)
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    t = time.time()
    print(jax.devices())
    bank(args.folder, args.shard, args.n, 240)
    print("elapsed", time.time() - t)
