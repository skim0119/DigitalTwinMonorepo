"""Analytical discrete sensitivities for subsequent tip motion. Simulation only.

Run task_metric.py TRAINING_DIR OUTPUT_DIR. Builds the tangent metric and
checks its directional derivatives independently by central differences.
"""

from pathlib import Path
import argparse
import hashlib
import time

import jax
import jax.numpy as j
import numpy as np

import kernel as k
import loop as l
import simulate as s
import diagnostic as diag
import strong_probe as sp

PEAK = 33
SEED = 91604


def lift(state, p):
    """Change the reference coordinates, holding elastic and branch strains fixed."""
    P = k.exp(p.reshape(19, 3))
    Q = k.product(P, k.product(k.inverse(state[1]), state[0]))
    return (Q, P, *state[2:])


def response(state, p, commands):
    def sample(x, block):
        def step(i, current):
            return k.advance(current, block[i], s.DT, s.C)[0]

        x = jax.lax.fori_loop(0, block.shape[0], step, x)
        return x, k.kinematics(x[0], s.C)[0][-1]

    return jax.lax.scan(sample, lift(state, p), commands.reshape(-1, sp.S, 6))[1]


def body(q, dq):
    return 2 * k.product(k.inverse(q), dq)[..., :3]


def tangent(state, p, commands, v):
    q, dq = jax.jvp(lambda a: response(state, a, commands), (p,), (v,))
    return q, body(q, dq)


def nominal():
    f = np.ones((2, 5))
    state, _ = l.play(jax.vmap(lambda _: s.blank())(j.arange(2)), f, l.ACT[[20, 23]])
    return diag.settle(state, f)


def chain(p):
    """Body differential of the ordered product at the spring references."""

    def tip(a):
        return k.kinematics(k.exp(a.reshape(19, 3)), s.C)[0][-1]

    q = tip(p)
    return jax.vmap(lambda v: body(q, jax.jvp(tip, (p,), (v,))[1]))(j.eye(57)).T


def metrics(jac):
    # target, direction, sample, Cartesian component, initial rest coordinate
    def gram(z):
        a = z.reshape(2, -1, 57)
        return a.transpose(0, 2, 1) @ a / (a.shape[1] // 3)

    during = gram(jac[:, :, : sp.T])
    after = gram(jac[:, :, -1])
    return during, after, 0.5 * (during + after)


def generate(root, out):
    start = time.perf_counter()
    out.mkdir(exist_ok=True, parents=True)

    def note(*msg):
        print(round(time.perf_counter() - start, 2), *msg, flush=True)

    note(jax.devices())
    state, goal, pose = nominal()
    with np.load(root / "tc-targets.npz") as a:
        np.testing.assert_allclose(goal, a["rest"][1:], atol=1e-10, rtol=0)
        np.testing.assert_allclose(pose, a["poses"][1:, -1], atol=1e-8, rtol=0)
    note("verified nominal endpoints")
    x = goal.reshape(2, 57)
    cmd = j.asarray(sp.command(PEAK))

    def inputs(n):
        ix = np.repeat(np.arange(2), 6 * n)
        return (
            jax.tree.map(lambda a: a[ix], state),
            x[ix],
            cmd[np.tile(np.repeat(np.arange(6), n), 2)],
        )

    basis = j.tile(j.eye(57), (12, 1))
    q, columns = jax.device_get(jax.jit(jax.vmap(tangent))(*inputs(57), basis))
    assert np.isfinite(columns).all()
    q = q[::57]
    jac = columns.reshape(2, 6, 57, 500, 3).transpose(0, 1, 3, 4, 2)
    during, after, metric = metrics(jac)
    spectrum = np.linalg.eigvalsh(metric)
    assert spectrum.min() > -1e-8
    note(
        "metric eigenvalues",
        spectrum[:, [0, -1]],
        "trace",
        metric.trace(axis1=1, axis2=2),
    )
    direct = np.asarray(jax.vmap(chain)(x))
    # Check a fixed random direction per target/route. Keep comparisons separate
    # because friction and yield switches may change branch under perturbations.
    rng = np.random.default_rng(SEED)
    vectors = rng.normal(size=(12, 57))
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    expected = np.einsum("stij,sj->sti", jac.reshape(12, 500, 3, 57), vectors)
    steps = np.array([1e-5, 1e-7])
    states, p, u = inputs(4)
    eps = np.array([steps[0], -steps[0], steps[1], -steps[1]])
    offset = (vectors[:, None, :] * eps[None, :, None]).reshape(-1, 57)
    val = jax.jit(jax.vmap(response))(states, p + offset, u).reshape(12, 2, 2, 500, 4)
    num = np.asarray(
        body(
            q[:, None], (val[:, :, 0] - val[:, :, 1]) / (2 * steps[None, :, None, None])
        )
    )
    rel = (
        np.linalg.norm(num - expected[:, None], axis=(2, 3))
        / np.linalg.norm(expected, axis=(1, 2))[:, None]
    )
    note("central difference relative errors", rel)
    assert np.isfinite(rel).all()
    np.savez_compressed(
        out / "metric.npz",
        jac=jac,
        during=during,
        after=after,
        metric=metric,
        goal=goal,
        chain=direct,
        pose=pose,
        peak_n=PEAK,
        steps=steps,
        vectors=vectors,
        fd=num,
        relative_error=rel,
        target_q=q,
        fit_sha256=hashlib.sha256(s.CONFIG.read_bytes()).hexdigest(),
    )
    note("saved metric.npz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    generate(args.root, args.out)
