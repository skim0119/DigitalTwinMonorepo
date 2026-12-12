"""Six-tendon control authority audit with full state, finer inputs and extra decisions.

Base pulses and local refinements are scored on the same 20+5 s horizon.
The full 60 s release is always executed on the plant. No device interface.
"""

from pathlib import Path
import sys
import time
import numpy as np
import jax
import jax.numpy as j
import loop as l
import simulate as s
import kernel as k
import counterfactual as cf

BASIC = l.ACT[l.ACT.sum(1) <= 33]
# Route index fractions are positions between consecutive routes, not world angles.
PHASE = np.concatenate([np.arange(6) + v for v in (0, 0, 0, 0, 0.5, 0.5)])
STENCIL = np.asarray(
    [
        (da, df)
        for da in [-0.25, -0.125, 0, 0.125, 0.25]
        for df in [-3, 0, 3]
        if da or df
    ]
)


def neighborhood(cost):
    # Retain the best two non-idle starting points even when idle is best.
    order = np.argsort(cost[:, 1:], axis=1, kind="stable")[:, :2]
    phase = PHASE[order][:, :, None] + STENCIL[:, 0]
    force = np.minimum(33, BASIC[1:].sum(1)[order][:, :, None] + STENCIL[:, 1])
    i = np.floor(phase).astype(int)
    t = (phase - i)[..., None]
    return (
        force[..., None] * ((1 - t) * l.SINGLE[i % 6] + t * l.SINGLE[(i + 1) % 6])
    ).reshape(len(cost), -1, 6)


def metrics(st):
    angle = j.linalg.norm(k.log(st[0][-1]))
    twist = j.abs(st[2][-1, 2])
    elastic = j.linalg.norm(st[2][-1, :2])
    return j.stack([angle, twist, elastic])


def one(st, c, u, t):
    a = j.clip(j.minimum(t, l.WRITE - t), 0, 1)
    nxt, dp = k.advance(st, u * a, s.DT, c)
    return nxt, j.linalg.norm(dp, axis=-1)


@jax.jit
@jax.vmap
def candidates(st, f, options):
    c = l.model(f)

    def trial(u):
        def step(i, carry):
            x, peak = carry
            nxt, _ = one(x, c, u, (i + 1) * s.DT)
            return nxt, j.maximum(metrics(nxt), peak)

        end, peak = jax.lax.fori_loop(0, (l.WRITE + 5) * s.HZ, step, (st, metrics(st)))
        p = k.log(end[1])
        return j.sum(p * p), peak

    return jax.vmap(trial)(options)


@jax.jit
@jax.vmap
def execute(state, f, u):
    c = l.model(f)

    def second(st, h):
        def step(i, carry):
            x, peak, travel = carry
            nxt, path = one(x, c, u, h + (i + 1) * s.DT)
            return nxt, j.maximum(peak, metrics(nxt)), travel + path

        st, peak, d = jax.lax.fori_loop(0, s.HZ, step, (st, metrics(st), j.zeros(19)))
        _, _, centers = k.kinematics(st[0], c)
        sep = j.linalg.norm(centers[cf.LEFT] - centers[cf.RIGHT], axis=1)
        return st, (peak, d, (sep / cf.MIN).min())

    end, (peaks, paths, ratio) = jax.lax.scan(second, state, j.arange(l.WRITE + l.WAIT))
    return end, dict(
        rest=k.log(end[1]),
        q=k.log(end[0]),
        tip=l.observe(end)[-1],
        peak=peaks.max(0),
        travel=paths.sum(0),
        ratio=ratio.min(),
    )


def cohort(root, group):
    if group == "fixture":
        spec, u, _ = l.initial()
        f = np.ones((l.N, 5))
        with np.load(root / "tc-oracle.npz") as d:
            init = d["rest"][0, : l.N]
    else:
        spec, u, f = l.initial(seed=52103)
        total = u.sum(1, keepdims=True)
        u *= (24 + (total - 24) * 9 / 16) / total
        with np.load(root / "tc-home-capped.npz") as d:
            init = d["rest"][0, : l.N]
            np.testing.assert_allclose(d["u"], u)
            np.testing.assert_allclose(d["f"], f)
    st, row = l.start(spec, f, u, np.full(l.N, group == "fixture"))
    np.testing.assert_allclose(row["rest"], init, atol=1.0e-10)
    return st, f, init


def run(root, group, method):
    state, f, init = cohort(root, group)
    basic = np.tile(BASIC, (len(f), 1, 1))
    nsteps = 8 if method == "fine" else 4
    rows = []
    for j0 in range(nsteps):
        tic = time.time()
        cost, peak = jax.device_get(candidates(state, f, basic))
        opts = basic
        if method == "fine":
            more = neighborhood(cost)
            c2, p2 = jax.device_get(candidates(state, f, more))
            cost, peak, opts = [
                np.concatenate([a, b], axis=1)
                for a, b in [(cost, c2), (peak, p2), (basic, more)]
            ]
        idx = cost.argmin(1)
        force = opts[np.arange(len(f)), idx]
        state, out = execute(state, f, force)
        out = jax.device_get(out)
        rows.append(dict(**out, forces=force, choice=idx, cost=cost, tested=peak))
        print(
            group,
            method,
            j0 + 1,
            round(l.rms(out["rest"]), 6),
            "peak",
            np.degrees(out["peak"]).max(0).round(3),
            "max tested",
            np.degrees(peak).max((0, 1)).round(3),
            "distance",
            out["ratio"].min().round(3),
            "seconds",
            round(time.time() - tic, 1),
            flush=True,
        )
        if j0 == 3:
            extra = jax.device_get(l.relax(state, f))
    end = jax.device_get(l.relax(state, f)) if nsteps > 4 else extra
    out = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    if group == "tendon" and method == "base":
        with np.load(root / "tc-home-capped.npz") as d:
            np.testing.assert_allclose(
                out["rest"], d["rest"][1:, 4 * l.N : 5 * l.N], atol=1.0e-8
            )
    np.savez_compressed(
        root / f"tc-authority-{group}-{method}.npz",
        **out,
        init=init,
        f=f,
        basic=BASIC,
        stencil=STENCIL,
        **{"four_" + key: v for key, v in extra.items()},
        **{"end_" + key: v for key, v in end.items()},
    )


if __name__ == "__main__":
    run(Path(sys.argv[3]), sys.argv[1], sys.argv[2])
