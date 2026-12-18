"""Offset scan with the six-tendon simulator. No robot commands or hardware interface.

Run scan_motion.py OUTPUT_DIR [--hz 240]. Reuse the nominal decisions of
paired_program.py as fixed pulses, then track two laps by noisy tip feedback.
Each draw supplies both mirrored scans and all controls. No fitted plant
coefficients or hidden state from a test draw enter the feedback law.
"""

import argparse
import hashlib
from pathlib import Path
import time

import jax
import jax.numpy as j
import numpy as np

import kernel as k
import loop as l
import simulate as s
import counterfactual as cf
import paired_program as pp

SEED = 80127
N = 48
CONTROL, SAMPLE = 5, 20
ACQUIRE, PERIOD, LAPS = 60, 20, 2
DURATION = ACQUIRE + LAPS * PERIOD
RADIUS, OFFSET = 12.0, 20.0
# A then B. IDs are checked against both archives by the analysis script.
IDS = np.array([[16, 16, 16, 0], [13, 13, 1, 1]])
D = s.C["parent_guides"][0, :, :2]
D = D / np.linalg.norm(D, axis=1, keepdims=True)
# program, wait, no flow during preparation, reverse the sign.
PREPARATIONS = ["program", "wait", "disabled", "opposite"]
# Additional pose controllers adjust the same position error with measured tilt.
CASES = [
    "program",
    "wait",
    "disabled",
    "opposite",
    "wait_tilt",
    "program_tilt",
    "wait_strong",
    "wait_preload",
]
BRANCH = np.array([0, 1, 2, 3, 1, 0, 1, 1])
GAMMA = np.array([0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.3, 0.0])
PRELOAD = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])


def inputs():
    rng = np.random.default_rng(SEED)
    factors = np.vstack((np.ones(5), l.perturb(rng, N)))
    factors = np.repeat(factors, 2, axis=0)
    side = np.tile([1.0, -1.0], N + 1)
    noise = rng.normal(size=(len(side), DURATION * CONTROL, 6)) * l.SIGMA
    # First two scans illustrate the nominal fit, with the same noisy sensing.
    ids = IDS[(side < 0).astype(int)]
    plans = pp.ACTIONS[np.stack([ids, np.zeros_like(ids), ids, ids[::-1]])]
    return factors, side, noise, plans


def reference(t, side):
    # Move to the center, extend to the outer rim and then make two laps.
    t = j.asarray(t)
    gain = j.clip(t / 10, 0, 1)
    spread = 0.5 - 0.5 * j.cos(j.pi * j.clip((t - 50) / 10, 0, 1))
    a = 2 * j.pi * j.maximum(t - ACQUIRE, 0) / PERIOD
    return j.stack(
        [
            side * (OFFSET * gain + RADIUS * spread * j.cos(a)),
            RADIUS * spread * j.sin(a),
        ],
        axis=-1,
    )


def spacing(centers):
    return j.min(j.linalg.norm(centers[cf.LEFT] - centers[cf.RIGHT], axis=1) / cf.MIN)


def prepare(f, commands, flow, hz, initial=None):
    c = l.model(f)
    c = dict(c, rate=c["rate"] * flow)
    stride = hz // CONTROL

    def sample(carry, n):
        st, ratio = carry

        def step(i, x):
            t = (n * stride + i + 1) / hz
            index = j.minimum(n // (CONTROL * 150), 3)
            u = commands[index] * pp.envelope(t - index * 150, 90)
            return k.advance(x, u, 1 / hz, c)[0]

        st = jax.lax.fori_loop(0, stride, step, st)
        centers = k.kinematics(st[0], c)[2]
        return (st, j.minimum(ratio, spacing(centers))), None

    initial = s.blank() if initial is None else initial
    return jax.lax.scan(sample, (initial, j.array(j.inf)), j.arange(780 * CONTROL))[0]


def feedback(measured, now, nxt, integral, u, gamma, preload):
    # Project the tip rotation vector onto the lateral bending coordinates.
    tilt = j.rad2deg(j.stack([-measured[4], measured[3]]))
    error = now - measured[:2] - gamma * tilt
    vector = integral + 0.6 * error + 0.35 * (nxt - now) * CONTROL
    # Sum of the positive projections along the three antipodal pairs is
    # 1.5 times the desired resultant. Account for nominal channel gains.
    target = j.clip(
        (j.maximum(0, D @ vector) / 1.5 + preload) / s.C["tendon_gains"], 0, 8
    )
    return integral + 0.45 * error / CONTROL, u + j.clip(
        target - u, -5 / CONTROL, 5 / CONTROL
    )


def scan(state, f, side, noise, gamma, preload, hz):
    # In the zero-rate control only the preparation was changed.
    c = l.model(f)
    stride = hz // SAMPLE
    count = SAMPLE // CONTROL

    def block(carry, iw):
        st, u, integral = carry
        i, w = iw
        y = l.observe(st)[-1] + w
        integral, new = feedback(
            y,
            reference(i / CONTROL, side),
            reference((i + 1) / CONTROL, side),
            integral,
            u,
            gamma,
            preload,
        )

        def sample(x, n):
            def step(a, acc):
                q, total = acc
                force = u + (n * stride + a + 1) / (stride * count) * (new - u)
                q, dp = k.advance(q, force, 1 / hz, c)
                return q, total + j.sum(j.linalg.norm(dp, axis=1))

            x, path = jax.lax.fori_loop(0, stride, step, (x, j.array(0.0)))
            o, ends, centers = k.kinematics(x[0], c)
            return x, (ends[-1] * 1000, o[-1], spacing(centers), path)

        st, (pos, rot, ratio, path) = jax.lax.scan(sample, st, j.arange(count))
        # Retain the full 3D geometry at one-second intervals in the output.
        o, ends, _ = k.kinematics(st[0], c)
        return (st, new, integral), dict(
            tip=pos,
            rot=rot,
            ratio=ratio.min(),
            travel=path.sum(),
            measured=y,
            force=new,
            pose=ends * 1000,
            orientation=o,
        )

    (final, _, _), r = jax.lax.scan(
        block, (state, j.zeros(6), j.zeros(2)), (j.arange(DURATION * CONTROL), noise)
    )
    for name in ("pose", "orientation"):
        r[name] = r[name][CONTROL - 1 :: CONTROL]
    r["tip"] = r["tip"].reshape(-1, 3)
    r["rot"] = r["rot"].reshape(-1, 4)
    r["reference"] = k.log(final[1])
    return r


def run(folder, hz):
    start = time.perf_counter()

    def note(*a):
        print(round(time.perf_counter() - start, 2), *a, flush=True)

    folder.mkdir(exist_ok=True, parents=True)
    note(jax.devices(), hz)
    f, side, noise, plans = inputs()
    n = len(f)
    flow = np.repeat([True, True, False, True], n)
    prep = jax.jit(jax.vmap(lambda a, b, c: prepare(a, b, c, hz)))
    init, rat = prep(np.tile(f, (4, 1)), plans.reshape(-1, 4, 6), flow)
    note("prepared", np.asarray(rat).min())
    base = jax.jit(jax.vmap(pp.snapshot))(init)
    base = {
        ("initial_" + name): np.asarray(v).reshape(4, n, *v.shape[1:])
        for name, v in base.items()
    }
    fn = jax.jit(jax.vmap(lambda *xs: scan(*xs, hz)))
    rows = []
    for i, name in enumerate(CASES):
        b = BRANCH[i]
        st = jax.tree.map(lambda x: x[b * n : (b + 1) * n], init)
        r = jax.device_get(
            fn(st, f, side, noise, np.full(n, GAMMA[i]), np.full(n, PRELOAD[i]))
        )
        for a in r.values():
            assert np.isfinite(a).all()
        a = np.asarray(k.log(r["rot"][:, ACQUIRE * SAMPLE :]))
        note(
            name,
            "rotation-vector RMS (deg)",
            np.rad2deg(np.mean((a**2).sum(-1)) ** 0.5),
            "largest integrated flow (deg)",
            np.rad2deg(r["travel"].sum(-1).max()),
        )
        rows.append(r)
    data = {name: np.stack([r[name] for r in rows]) for name in rows[0]}
    # The plotting snapshot uses the first (nominal) pair. Keep all trial tips.
    for name in ("pose", "orientation"):
        data[name] = data[name][:, :2]
    data.update(
        base,
        summary_ratio=np.asarray(rat).reshape(4, n),
        plans=plans,
        f=f,
        side=side,
        noise=noise,
        seed=SEED,
        gamma=GAMMA,
        preload=PRELOAD,
        policies=CASES,
        branch=BRANCH,
        direction=D,
        gains=s.C["tendon_gains"],
        hz=hz,
        fit_sha256=hashlib.sha256(s.CONFIG.read_bytes()).hexdigest(),
    )
    np.savez_compressed(folder / f"scan-{hz}.npz", **data)
    note("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--hz", type=int, choices=(240, 480), default=240)
    args = parser.parse_args()
    run(args.folder, args.hz)
