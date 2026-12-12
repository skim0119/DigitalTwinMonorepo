"""Sparse-marker feedback vs an initialized twin with no further observation.
Numerical plant only. Every pulse is propagated with all six tendon channels.
"""

from pathlib import Path
import sys
import time
import jax
import jax.numpy as j
import numpy as np
import loop as l
import kernel as k
import simulate as s

N = l.N
NOM = np.tile(l.NOM, (N, 1))


def features(obs):
    return l.vec(obs[:, 15:] / l.SIGMA)


def fit(root):
    """Sample-covariance estimator of terminal rotations and branch states."""
    X, T = [], []
    for i in range(4):
        with np.load(root / f"tc-train{i}.npz") as d:
            X.append(features(d["poses"]))
            T.append(np.hstack([l.vec(d[key]) for key in ("q", "rest", "z")]))
    x, t = map(np.vstack, (X, T))
    a, b = x.mean(0), t.mean(0)
    x -= a
    t -= b
    m = np.linalg.solve(x.T @ x + (len(x) - 1) * np.eye(x.shape[1]), x.T @ t)

    def infer(obs):
        h = b + (features(obs) - a) @ m
        q, p, z = np.split(h, [57, 114], axis=-1)
        return recover(
            q.reshape(-1, 19, 3), p.reshape(-1, 19, 3), z.reshape(-1, 2, 19, 3)
        )

    return infer


@jax.jit
@jax.vmap
def recover(q, p, z):
    Q, P = k.exp(q), k.exp(p)
    # No external tendon load or contact at the observation boundary.
    base = s.blank()
    return (Q, P, k.log(k.product(k.inverse(P), Q)), z, *base[4:])


def join(*groups):
    return jax.tree.map(lambda *xs: j.concatenate(xs), *groups)


def part(a, i):
    return jax.tree.map(lambda x: x[i * N : (i + 1) * N], a)


def targets(root):
    # One fully specified resting posture from a simulated pulse on a relaxed arm.
    ui = l.ACT[[0, 20, 23]]
    f = np.tile(l.NOM, (len(ui), 1))
    state, row = l.play(jax.vmap(lambda _: s.blank())(j.asarray(ui)), f, ui)
    end = jax.device_get(l.relax(state, f))
    np.savez_compressed(
        root / "tc-targets.npz", forces=ui, **end, transient=row["poses"]
    )
    print("targets", ui, np.degrees(end["poses"][:, -1, -1, 3:]), flush=True)
    return end["rest"]


def repeat(x, m):
    return np.concatenate([x] * m)


def compare(root, task):
    # Four per-history comparisons using paired noise. No oracle inputs in feedback.
    infer = fit(root)
    spec, u, shift = l.initial()
    rng = np.random.default_rng(442)
    if task == "home":
        goal = np.zeros((N, 19, 3))
    else:
        ref = targets(root)
        goal = ref[1 + np.arange(N) % 2]
    # Layout: nominal feedback, shifted feedback, shifted initial-only, shifted oracle.
    # The shifted oracle uses exact coefficients in addition to full state.
    f = np.vstack([NOM, shift, shift, shift])
    state, row = l.start(np.tile(spec, (4, 1)), f, repeat(u, 4), np.zeros(4 * N, bool))
    data = []
    print("start", l.stats(row), flush=True)
    for i in range(l.H):
        tic = time.time()
        noise = rng.normal(size=(N, l.WAIT, 3, 6)) * l.SIGMA
        read = infer(np.asarray(row["poses"][: 2 * N]) + repeat(noise, 2))
        if i == 0:
            twin = part(read, 1)
        plan = join(read, twin, part(state, 3))
        cost = np.asarray(
            l.choices(plan, np.vstack([NOM, NOM, NOM, shift]), repeat(goal, 4))
        )
        ids = cost.argmin(1)
        pred = np.asarray(k.log(plan[1]))
        data.append(dict(**jax.device_get(row), cost=cost, ids=ids, pred=pred))
        together, out = l.play(
            join(state, twin),
            np.vstack([f, NOM]),
            l.ACT[np.r_[ids, ids[2 * N : 3 * N]]],
        )
        twin = part(together, 4)
        state, row = jax.tree.map(lambda x: x[: 4 * N], (together, out))
        print(
            "step",
            i,
            [float(l.rms(part(row, t)["rest"] - goal)) for t in range(4)],
            "est",
            [float(l.rms(part(pred, t) - part(data[-1], t)["rest"])) for t in range(4)],
            round(time.time() - tic, 1),
            flush=True,
        )
    last = jax.device_get(l.relax(state, f))
    l.save(root / f"tc-{task}.npz", data, row, last, goal=goal, u=u, f=f, act=l.ACT)


if __name__ == "__main__":
    compare(Path(sys.argv[2]), sys.argv[1])
