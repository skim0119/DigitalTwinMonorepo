"""One neutral arm, two programmed rests. Nominal simulation only.

Run paired_program.py OUTPUT_DIR [--hz 240]. The planner has the exact full
state. Its counterfactual replays the winning commands with zero plastic rate.
No state, action or training data are borrowed from the 96-history comparison.
"""

import argparse
import hashlib
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

import kernel as k
import simulate as s
import loop as l
import counterfactual as cf
from task_metric import chain

WRITE, WAIT, FINAL, STEPS = 90, 60, 600, 4
HZ_OUT = 5
ACTIONS = l.ACT[:19]  # idle and each single at 17, 21 and 26 N
GOAL = np.zeros((2, 19, 3))
GOAL[:, 13:18, 1] = np.deg2rad([[7.0], [-7.0]])  # left, right in base x
FLOW = np.array([True, True, False, False])


def envelope(t, duration):
    return j.clip(j.minimum(t, duration - t), 0, 1)


def trajectory(st, u, flow, hz, write, wait):
    c = dict(s.C, rate=s.C["rate"] * flow)
    stride = hz // HZ_OUT

    def frame(x, n):
        def step(i, q):
            t = (n * stride + i + 1) / hz
            return k.advance(q, envelope(t, write) * u, 1 / hz, c)[0]

        x = jax.lax.fori_loop(0, stride, step, x)
        r, p, ctr = k.kinematics(x[0], c)
        ratio = j.linalg.norm(ctr[cf.LEFT] - ctr[cf.RIGHT], axis=1) / cf.MIN
        return x, dict(tip=p[-1] * 1000, rot=r[-1], ratio=ratio.min())

    return jax.lax.scan(frame, st, j.arange((write + wait) * HZ_OUT))


def snapshot(st):
    r, p, _ = k.kinematics(st[0], s.C)
    return dict(orientation=r, pose=p * 1000, reference=k.log(st[1]))


def choose(p, C):
    # Evaluate only the two fitted-model forecasts. Apply each winner ALSO
    # to the paired zero-rate state, with no optimization on that model.
    err = (p[:2] - GOAL[:, None]).reshape(2, len(ACTIONS), 57)
    score = np.linalg.norm(err @ C.transpose(0, 2, 1), axis=2)
    ids = np.tile(score.argmin(1), 2)
    return ids, score


def run(folder, hz):
    assert hz % HZ_OUT == 0
    now = time.perf_counter()
    print(jax.devices(), "Hz", hz, flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    C = np.asarray(jax.vmap(chain)(j.asarray(GOAL.reshape(2, 57))))
    # A separate identical copy of every coordinate, including slip and stops.
    st = jax.tree.map(lambda a: j.repeat(a[None], 4, axis=0), s.blank())
    snap = jax.jit(jax.vmap(snapshot))
    initial = {f"initial_{i}": np.asarray(x) for i, x in enumerate(st)}
    snapshots = [jax.device_get(snap(st))]
    ids, scores, predictions, traces = [], [], [], []

    def batch(write, wait):
        def branch(state, u, flow):
            return trajectory(state, u, flow, hz, write, wait)

        return jax.jit(jax.vmap(branch))

    play = batch(WRITE, WAIT)
    n = len(ACTIONS)
    for i in range(STEPS):
        many = jax.tree.map(lambda x: j.repeat(x, n, axis=0), st)
        final, trace = play(many, np.tile(ACTIONS, (4, 1)), np.repeat(FLOW, n))
        p = np.asarray(k.log(final[1])).reshape(4, n, 19, 3)
        ix, score = choose(p, C)
        assert np.isfinite(score).all()
        keep = ix + n * np.arange(4)
        st, tr = jax.tree.map(lambda x: x[keep], (final, trace))
        ids.append(ix)
        scores.append(score)
        predictions.append(p[:2])
        snapshots.append(jax.device_get(snap(st)))
        traces.append(jax.device_get(tr))
        print(
            round(time.perf_counter() - now, 2),
            i + 1,
            ix,
            np.rad2deg(score.min(1)),
            flush=True,
        )

    # All six inputs identically zero from the end of the fourth trapezoid.
    for duration in (240 - WAIT, FINAL - 240):
        st, trace = batch(0, duration)(st, np.zeros((4, 6)), FLOW)
        traces.append(jax.device_get(trace))
        snapshots.append(jax.device_get(snap(st)))
    data = {key: np.stack([d[key] for d in snapshots], axis=1) for key in snapshots[0]}
    data.update(
        {key: np.concatenate([d[key] for d in traces], axis=1) for key in traces[0]}
    )
    data.update(
        initial,
        actions=ACTIONS,
        ids=ids,
        scores=scores,
        predictions=predictions,
        hz=hz,
        sample=HZ_OUT,
        write=WRITE,
        wait=WAIT,
        goal=GOAL,
        chain=C,
        flow=FLOW,
        fit_sha256=hashlib.sha256(s.CONFIG.read_bytes()).hexdigest(),
    )
    for key in ("pose", "orientation", "tip", "rot", "reference", "ratio"):
        assert np.isfinite(data[key]).all()
    assert np.all(data["reference"][2:] == 0)
    print("min separation ratio", data["ratio"].min(1), flush=True)
    for i in (-2, -1):
        x = data["pose"][:, i, -1]
        print(
            "at",
            [240, 600][i],
            "s",
            x,
            "gap",
            np.linalg.norm(x[::2] - x[1::2], axis=1),
            "deg",
            np.rad2deg(k.log(data["orientation"][:, i, -1]))[:, 1],
            flush=True,
        )
    np.savez_compressed(folder / f"paired-{hz}.npz", **data)
    print("done", round(time.perf_counter() - now, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--hz", type=int, default=240, choices=(240, 480))
    args = p.parse_args()
    run(args.folder, args.hz)
