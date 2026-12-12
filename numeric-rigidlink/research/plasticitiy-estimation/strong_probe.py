"""Probe the same programmed and homed arms across first yield. Simulation only.

Pass the folder with single-{home,program}.npz, a fresh output folder and task.
The two policies, each counterfactual and each command start from a verified
copy. No controller runs during these probes.
"""

import argparse
import hashlib
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np

import control as ctrl
import counterfactual as cf
import diagnostic
import kernel as k
import loop as l
import simulate as s

PEAKS = np.array([5, 12, 15, 17, 21, 26, 33])
POLICIES = ["feedback", "direct_tip"]
MODES = ["actual", "frozen", "transplant", "transplant_frozen", "repair"]
N = l.N
B = len(POLICIES) * N
M = len(MODES)
PER = M * B + 6
HZ = 5
MOTION = 40
REST = 60
T = MOTION * HZ
S = s.HZ // HZ


def select(tree, ix):
    return jax.tree.map(lambda x: x[ix], tree)


def swap(tree, donors):
    """Assign the equilibrium reference only. Recompute dependent strain."""
    q = tree[0]
    ref = donors[1]
    return (q, ref, k.log(k.product(k.inverse(ref), q)), *tree[3:])


def initialize(archive, task):
    with np.load(archive) as z:
        a = dict(z)
    assert a["fit_sha256"].item() == hashlib.sha256(s.CONFIG.read_bytes()).hexdigest()
    assert not a["u2"].any()
    rows = np.concatenate(
        [list(a["policies"]).index(p) * N + np.arange(N) for p in POLICIES]
    )
    actual_f = ctrl.repeat(a["f"], len(POLICIES))
    f = np.vstack((actual_f, np.ones((3, 5))))
    u = np.vstack((ctrl.repeat(a["u"], len(POLICIES)), l.ACT[[0, 20, 23]]))
    state, row = l.play(jax.vmap(lambda _: s.blank())(j.asarray(u)), f, u)
    target = select(state, slice(B, None))
    np.testing.assert_allclose(row["rest"][:B], a["rest"][0, rows], atol=1e-9, rtol=0)
    for i, idx in enumerate(a["ids"][:, rows]):
        state, row = l.play(state, f, np.vstack((l.ACT[idx], np.zeros((3, 6)))))
        np.testing.assert_allclose(
            row["rest"][:B], a["rest"][i + 1, rows], atol=1e-9, rtol=0
        )
        print("checked boundary", i + 1, flush=True)
    state = ctrl.join(select(state, slice(B)), target)
    state, ref, initial = diagnostic.settle(state, f)
    goals = np.zeros(N, int) if task == "home" else 1 + np.arange(N) % 2
    np.testing.assert_allclose(ref[:B], a["final_rest"][rows], atol=1e-9, rtol=0)
    np.testing.assert_allclose(initial[:B], a["final_pose"][rows], atol=1e-8, rtol=0)
    np.testing.assert_allclose(ref[B:][goals], a["goal"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        initial[B:][goals, -1], a["tip_target"], atol=1e-8, rtol=0
    )
    actual = select(state, slice(B))
    target = select(state, slice(B, None))
    matched = select(target, np.tile(goals, len(POLICIES)))
    transplant = swap(matched, actual)
    repair = swap(actual, matched)
    all_states = ctrl.join(
        actual, actual, transplant, transplant, repair, target, target
    )
    all_f = np.vstack(
        (actual_f, actual_f, np.ones((2 * B, 5)), actual_f, np.ones((6, 5)))
    )
    frozen = np.r_[np.repeat([0, 1, 0, 1, 0], B), np.repeat([0, 1], 3)]
    target_ids = M * B + np.tile(goals, M * len(POLICIES)) + 3 * frozen[: M * B]
    assert len(frozen) == PER
    return all_states, all_f, frozen, target_ids, goals


def command(peak):
    t = (np.arange((MOTION + REST) * s.HZ) + 1) * s.DT

    def trapezoid(t):
        return np.clip(np.minimum(t, 20 - t), 0, 1)

    return peak * (
        l.SINGLE[:, None, :] * trapezoid(t)[None, :, None]
        + np.roll(l.SINGLE, 3, axis=0)[:, None, :] * trapezoid(t - 20)[None, :, None]
    )


def probe(st, f, freeze, route, commands):
    c = l.model(f)
    c["rate"] = c["rate"] * (1 - freeze)
    y = c["yield_angle"][:, 0] * (1 - c["bend_yield_spread"])

    def step(i, carry):
        x, peak, bend, twist = carry
        radius = j.linalg.norm(x[2][:, :2], axis=1)
        nxt, dp = k.advance(x, commands[route, i], s.DT, c)
        return (
            nxt,
            j.maximum(peak, radius / y),
            bend + j.linalg.norm(dp[:, :2], axis=1),
            twist + j.abs(dp[:, 2]),
        )

    def frame(carry, t):
        cur = jax.lax.fori_loop(t * S, (t + 1) * S, step, carry)
        orient, ends, centers = k.kinematics(cur[0][0], c)
        ratio = j.linalg.norm(centers[cf.LEFT] - centers[cf.RIGHT], axis=-1) / cf.MIN
        return cur, (orient[-1], 1000 * ends[-1], ratio.min())

    init = k.kinematics(st[0], c)[0][-1]
    zero = j.zeros(19)
    a, (qa, pa, da) = jax.lax.scan(frame, (st, zero, zero, zero), j.arange(T))
    b, (qb, pb, db) = jax.lax.scan(frame, a, j.arange(T, T + REST * HZ))
    return dict(
        initial=init,
        q=j.vstack((qa, qb)),
        pos=j.vstack((pa, pb)),
        clearance=j.minimum(da.min(), db.min()),
        peak=a[1],
        bend=a[2],
        twist=a[3],
        release_bend=b[2] - a[2],
        release_twist=b[3] - a[3],
        final=k.log(b[0][1]),
    )


batch = jax.jit(jax.vmap(probe, in_axes=(0, 0, 0, 0, None)))


def relative(q0, q):
    x, w = -q0[..., :3], q0[..., 3:]
    y, v = q[..., :3], q[..., 3:]
    return np.concatenate(
        (w * y + v * x + np.cross(x, y), w * v - (x * y).sum(-1, keepdims=True)),
        axis=-1,
    )


def angle2(p, q):
    d = relative(p, q)
    return (
        np.degrees(
            2 * np.arctan2(np.linalg.norm(d[..., :3], axis=-1), np.abs(d[..., 3]))
        )
        ** 2
    )


def reduce_one(x, ids):
    """Per-history errors keep all directions paired in downstream inference."""
    n = M * B
    q = x["q"]
    qr = relative(x["initial"][:, None], q)
    losses = dict(
        angle=angle2(q[:n], q[ids]),
        relative=angle2(qr[:n], qr[ids]),
        position=((x["pos"][:n] - x["pos"][ids]) ** 2).sum(-1),
    )
    r = {}
    for key, val in losses.items():
        r[key] = np.stack(
            [
                val[:, sl].mean(1)
                for sl in [
                    slice(T),
                    slice(0, T // 2),
                    slice(T // 2, T),
                    slice(T, None),
                    slice(-1, None),
                ]
            ],
            axis=-1,
        )
        r[key + "_curve"] = val.reshape(M, len(POLICIES), N, -1).mean(2)
    r["rest"] = ((np.degrees(x["final"][:n] - x["final"][ids]) ** 2).sum(-1)).mean(-1)
    r["initial"] = angle2(x["initial"][:n], x["initial"][ids])
    r["example"] = np.concatenate(
        (q[[0, N, ids[0]]], x["pos"][[0, N, ids[0]]]), axis=-1
    )
    for key in ("peak", "bend", "twist", "release_bend", "release_twist", "clearance"):
        r[key] = x[key]
    return r


def run(src, out, task):
    tic = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    archive = src / f"single-{task}.npz"
    states, f, freeze, ids, goals = initialize(archive, task)
    states = jax.tree.map(lambda x: j.concatenate([x] * 6), states)
    factors = np.tile(f, (6, 1))
    routes = np.repeat(np.arange(6), PER)
    for force in PEAKS:
        cmd = command(force)
        result = jax.device_get(batch(states, factors, np.tile(freeze, 6), routes, cmd))
        rows = [
            reduce_one({k: v[i * PER : (i + 1) * PER] for k, v in result.items()}, ids)
            for i in range(6)
        ]
        arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
        assert all(np.isfinite(v).all() for v in arrays.values())
        assert (arrays["bend"][:, freeze == 1] == 0).all()
        assert (arrays["twist"][:, freeze == 1] == 0).all()
        assert np.max(arrays["initial"][:, 2 * B : 4 * B]) < 1e-16
        path = out / f"{task}-{force:02}.npz"
        np.savez_compressed(
            path,
            **arrays,
            policies=POLICIES,
            modes=MODES,
            peak_n=force,
            order=l.ORDER,
            goals=goals,
            targets=ids,
            frozen=freeze,
            seed=52361,
            hz=HZ,
            source_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            fit_sha256=hashlib.sha256(s.CONFIG.read_bytes()).hexdigest(),
        )
        print(
            task,
            "saved",
            path.name,
            "seconds",
            round(time.monotonic() - tic, 2),
            "yield",
            np.mean(arrays["peak"][:, :B].max(-1) > 1),
            "min ratio",
            arrays["clearance"].min(),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=["program", "home"])
    args = parser.parse_args()
    print(jax.devices(), flush=True)
    run(args.source, args.output, args.task)
