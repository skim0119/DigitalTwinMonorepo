"""Independent numerical checks for the angular homing barrier. Simulation only."""

import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as j
import kernel as k
import loop as l
import simulate as s
import counterfactual as cf
from authority import cohort, metrics


def coefficients():
    c = s.C
    y = c["yield_angle"][-1, 0] * (1 + c["bend_yield_spread"] * np.array([-1, 1]))
    return np.array(y), float(c["rate"][-1, 0]), float(c["bend_flow_exponent"][-1, 0])


def ideal(path):
    y, a, n = coefficients()
    cap = y[0] + np.deg2rad(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    # One initially coaxial reference. A known direction, independently prescribed
    # at the last joint. Select an intermediate angle for the last active sample.
    r = np.deg2rad(np.full(len(cap), 2.0))

    def F(t):
        excess = np.maximum(t[:, None] - y, 0)
        return np.minimum(excess, -np.expm1(-a / s.HZ) * y * (excess / y) ** n).mean(1)

    states = [r.copy()]
    commands = []
    for _ in range(45 * s.HZ):
        move = F(r + cap)
        finish = (move >= r) & (r > 0)
        u = np.where(r > 0, cap, 0)
        if finish.any():
            lo = np.zeros(len(cap))
            hi = cap.copy()
            for _ in range(55):
                mid = (lo + hi) / 2
                above = F(r + mid) >= r
                lo, hi = np.where(above, lo, mid), np.where(above, mid, hi)
            u[finish] = hi[finish]
        commands.append(u)
        r = np.maximum(0, r - move)
        states.append(r.copy())

    @jax.jit
    @jax.vmap
    def check(u):
        def bend(t):
            return k.exp(j.zeros((19, 3)).at[-1, 0].set(t))

        P = bend(np.deg2rad(2.0))
        Q = bend(-u[0])
        x = (Q, P, k.log(k.product(k.inverse(P), Q)), *s.blank()[3:])

        def step(st, next_angle):
            nxt, _ = k.advance(st, j.zeros(6), s.DT, s.C, prescribed=bend(-next_angle))
            return nxt, k.log(nxt[1][-1])

        return jax.lax.scan(step, x, j.r_[u[1:], 0.0])[1]

    actual = np.asarray(check(j.asarray(commands).T))
    expected = np.array(states).T
    np.testing.assert_allclose(actual[:, :, 0], expected[:, 1:], atol=1e-10, rtol=0)
    assert abs(actual[:, :, 1:]).max() < 1.0e-12
    print(
        "angles",
        np.degrees(cap),
        "time to zero",
        np.where(expected.min(1) == 0, np.argmax(expected == 0, 1) / s.HZ, -1),
        "maximum discrepancy",
        abs(actual[:, :, 0] - expected[:, 1:]).max(),
        flush=True,
    )
    np.savez_compressed(
        path / "tc-limit-ideal.npz",
        expected=expected,
        actual=actual,
        cap=cap,
        commands=np.array(commands).T,
        y=y,
        a=a,
        n=n,
    )


@jax.jit
@jax.vmap
def hold(state, u):
    # Compare six isolated pulls on the same initial fixtures, with the same
    # 1 s ramps, 60 s zero-input observation and 1 Hz spacing diagnostic.
    def one(duration):
        def second(x, h):
            def step(i, b):
                st, peak, path = b
                t = h + (i + 1) * s.DT
                force = j.clip(j.minimum(t, duration - t), 0, 1) * u
                nxt, dp = k.advance(st, force, s.DT, s.C)
                return (
                    nxt,
                    j.maximum(peak, metrics(nxt)),
                    path + j.linalg.norm(dp, axis=1),
                )

            st, peak, path = jax.lax.fori_loop(
                0, s.HZ, step, (x, metrics(x), j.zeros(19))
            )
            _, _, centers = k.kinematics(st[0], s.C)
            ratio = j.linalg.norm(centers[cf.LEFT] - centers[cf.RIGHT], axis=1) / cf.MIN
            return st, (peak, path, ratio.min())

        nxt, (peak, path, ratio) = jax.lax.scan(second, state, j.arange(duration + 60))
        return dict(
            rest=k.log(nxt[1]), peak=peak.max(0), travel=path.sum(0), ratio=ratio.min()
        )

    return jax.tree.map(lambda *xs: j.stack(xs), *[one(d) for d in (20, 60)])


def challenge(root):
    st, _, init = cohort(root, "fixture")
    forces = 33 * np.tile(l.SINGLE, (len(init), 1))
    out = jax.device_get(
        hold(jax.tree.map(lambda v: j.repeat(v, 6, axis=0), st), forces)
    )
    print(
        "activated",
        np.sum(out["travel"][:, :, -1] > 0, axis=0),
        "spacing flags",
        (out["ratio"] < 1).sum(0),
        flush=True,
    )
    np.savez_compressed(root / "tc-limit-hold.npz", **out, init=init, forces=forces)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    ideal(root)
    challenge(root)
