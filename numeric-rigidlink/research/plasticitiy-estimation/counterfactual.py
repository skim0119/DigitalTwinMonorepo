"""Matched-duration baseline and constitutive counterfactuals. No hardware commands."""

import sys
from pathlib import Path
import jax
import jax.numpy as j
import numpy as np
import simulate as s
import loop as l
import kernel as k
from spirob.geometry import read_link_geometry

_, _, R = read_link_geometry(s.PARAMS["geometry_file"])
LEFT, RIGHT = np.triu_indices(20, 4)
MIN = R[LEFT] + R[RIGHT]


def monitor(state, c, u):
    # Keep shapes at 1 Hz for a coarse diagnostic of possible self-intersection.
    def sample(x, r):
        def step(i, b):
            st, path = b
            t = r + (i + 1) / s.HZ
            force = j.clip(j.minimum(t, l.WRITE - t), 0, 1) * u
            nxt, dp = k.advance(st, force, s.DT, c)
            return nxt, path + j.linalg.norm(dp, axis=-1)

        st, d = jax.lax.fori_loop(0, s.HZ, step, (x, j.zeros(19)))
        orient, ends, centers = k.kinematics(st[0], c)
        sep = j.linalg.norm(centers[LEFT] - centers[RIGHT], axis=1)
        return st, dict(
            tip=ends[-1] * 1000,
            rot=k.log(orient[-1]),
            path=d,
            ratio=(sep / MIN).min(),
            ref=k.log(st[1]),
            curve=ends * 1000,
        )

    return jax.lax.scan(sample, state, j.arange(l.WRITE + l.WAIT))


def constants(f, law):
    c = l.model(f)
    return dict(
        c,
        rate=c["rate"] * (law == 0),
        ratios=c["ratios"] * (law != 2),
        softening_max=c["softening_max"] * (law != 2),
        fold_transient_ratio=c["fold_transient_ratio"] * (law != 2),
    )


@jax.jit
@jax.vmap
def replay(st, f, law, u):
    return monitor(st, constants(f, law), u)


@jax.jit
@jax.vmap
def tail(st, f, law):
    c = constants(f, law)

    def sample(x, _):
        nxt, travel, _ = l.pulse(x, c, j.zeros(6), 0, 10)
        return nxt, (l.observe(nxt), travel, k.log(nxt[1]))

    return jax.lax.scan(sample, st, None, length=18)[1]


def study(root, task):
    with np.load(root / f"tc-{task}.npz") as d:
        shift = slice(l.N, 2 * l.N)
        f = d["f"][shift]
        ids = d["ids"][:, shift]
        u = d["u"]
        poses = d["poses"][0, shift]
        p = d["final_rest"][shift]
        target = d["goal"]
    rng = np.random.default_rng(442)
    obs = poses + rng.normal(size=poses.shape) * l.SIGMA
    direction = obs[:, -5:, -1, 3:5].mean(1)
    angles = np.arange(6) * np.pi / 3
    axes = np.stack([np.sin(angles), -np.cos(angles)], axis=1)
    chan = (direction @ axes.T).argmin(1)
    alt = np.stack(
        [a * l.SINGLE[(chan + 3 * i) % 6] for i, a in enumerate([33, 26, 21, 17])]
    )
    direct = np.zeros_like(alt)
    direct[-1] = l.ACT[20 + 3 * (np.arange(l.N) % 2)]
    selected = l.ACT[ids]
    once = selected.copy()
    once[1:] = 0
    profiles = [
        np.zeros_like(alt),
        once,
        alt if task == "home" else direct,
        selected,
        selected,
        selected,
    ]
    # Each variant regenerates its own initial state under the identical tendon history.
    # The last two variants suppress the reference update or also remove relaxation.
    count = len(profiles) * l.N
    law = np.repeat([0, 0, 0, 0, 1, 2], l.N)
    f = np.tile(f, (len(profiles), 1))
    actions = np.concatenate(
        (np.tile(u, (len(profiles), 1))[None], np.concatenate(profiles, axis=1)), axis=0
    )
    st = jax.vmap(lambda _: s.blank())(j.asarray(law))
    rows = []
    for i, command in enumerate(actions):
        st, row = replay(st, f, law, command)
        rows.append(jax.device_get(row))
        print(
            task,
            i,
            "RMS residual",
            np.sqrt(
                np.mean(
                    np.sum(
                        np.degrees(
                            rows[-1]["ref"][:, -1]
                            - np.tile(target, (len(profiles), 1, 1))
                        )
                        ** 2,
                        -1,
                    ).reshape(6, -1),
                    axis=1,
                )
            ),
            flush=True,
        )
    view, travel, final = jax.device_get(tail(st, f, law))
    np.testing.assert_allclose(final[3 * l.N : 4 * l.N, -1], p, atol=1.0e-8)
    out = dict(poses=view, final=final, extra=travel, actions=actions, law=law)
    for key in ("tip", "rot", "ratio", "path", "ref", "curve"):
        a = np.stack([row[key] for row in rows])
        if key == "curve":
            # Save the complete centerline only for the closed-loop plant.
            a = a[:, 3 * l.N : 4 * l.N]
        if key in ("ref", "path"):
            a = a[:, :, ::5]
        out[key] = a
    print(
        "lowest center spacing to sum of radii",
        out["ratio"].min(),
        "cases",
        count,
        flush=True,
    )
    np.savez_compressed(root / f"tc-{task}-replay.npz", **out)


if __name__ == "__main__":
    study(Path(sys.argv[2]), sys.argv[1])
