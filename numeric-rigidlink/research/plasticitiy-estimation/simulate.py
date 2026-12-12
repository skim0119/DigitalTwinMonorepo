"""Numerical experiments on the arm-v2 fit. No hardware interface."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

import kernel as k
from spirob.config import load_config, overdamped_parameters
from solvers.overdamped import OverdampedSpiRob

jax.config.update("jax_enable_x64", True)
CONFIG = Path(__file__).resolve().parents[2] / "configs/fitted/arm-v2-120826.json"
PARAMS = overdamped_parameters(load_config(CONFIG))
C = k.constants(PARAMS)
HZ = 240
DT = 1 / HZ
SAMPLE = 48
IDENTITY = np.tile([0.0, 0.0, 0.0, 1.0], (19, 1))
STATIONS = j.array([2, 10, 19])


def parameters(yield_scale, rate_scale, gain, friction):
    return dict(
        C,
        yield_angle=j.asarray(C["yield_angle"]).at[:, :2].multiply(yield_scale),
        rate=j.asarray(C["rate"]).at[:, :2].multiply(rate_scale),
        tendon_gains=gain * C["tendon_gains"],
        breakaway_lever=friction * C["breakaway_lever"],
    )


def blank():
    return k.initial_state(j.asarray(IDENTITY))


def fixture(spec, c):
    # Impose known rotations at every joint. Constraint reactions are unobserved.
    angle, peak, center, width, dwell, twist = spec
    index = j.arange(19)
    phi = angle + twist * (index - center)
    profile = j.deg2rad(peak) * j.exp(-0.5 * ((index - center) / width) ** 2)
    top = profile[:, None] * j.stack([j.cos(phi), j.sin(phi), j.zeros(19)], axis=1)

    def step(i, state):
        seconds = (i + 1) * DT
        ramp = j.clip(j.minimum(seconds / 3, (21 - dwell - seconds) / 3), 0, 1)
        q = k.exp(top * ramp)
        return k.advance(state, j.zeros(6), DT, c, prescribed=q)[0]

    state = jax.lax.fori_loop(0, 21 * HZ, step, blank())
    # A stationary fixture supplies the reaction. Reset slip direction at handoff.
    return (*state[:-1], j.zeros_like(state[-1]))


def rollout(state, forces, c, stations=STATIONS):
    def sample(carry, rows):
        def step(i, carry):
            current, path, utilization = carry
            y = c["yield_angle"][:, 0] * (1 - C["bend_yield_spread"])
            rho = j.linalg.norm(current[2][:, :2], axis=-1) / y
            current, dp = k.advance(current, rows[i], DT, c)
            return (
                current,
                path + j.linalg.norm(dp, axis=1),
                j.maximum(utilization, rho.max()),
            )

        new = jax.lax.fori_loop(0, SAMPLE, step, carry)
        orient, ends, _ = k.kinematics(new[0][0], c)
        pose = j.concatenate([ends[stations] * 1000, k.log(orient[stations])], axis=1)
        return new, pose

    return jax.lax.scan(
        sample, (state, j.zeros(19), j.array(0.0)), forces.reshape(-1, SAMPLE, 6)
    )


def one(spec, factors, probe, test, mode):
    c = parameters(*factors)
    state = fixture(spec, c)
    q, p, e, z, h, prev, memory, slip = state
    if mode == "relaxed":
        state = (q, p, e, j.zeros_like(z), h, prev, memory, slip)
    if mode == "virgin":
        state = blank()
    (after, flow, rho), obs = rollout(state, probe, c)
    (final, _, _), pred = rollout(after, test, c)
    return dict(
        rest=k.log(state[1]),
        z=state[3],
        shape=obs,
        future=pred,
        path=flow,
        rho=rho,
        end=k.log(after[1]),
        final=k.log(final[1]),
    )


def experiments(seed):
    rng = np.random.default_rng(seed)
    # Contiguous blocks: inference library, independent nominal tests, paired shifts.
    bank, n = 768, 192
    base = rng.uniform(
        [0, 26, 15, 1.5, 0.45, -0.10],
        [2 * np.pi, 36, 18, 2.5, 2.25, 0.10],
        (bank + n, 6),
    )
    shifted = base[bank:].copy()
    shifted[:, 5] *= 2
    cases = np.vstack([base, shifted])
    factors = np.ones((len(cases), 4))
    factors[bank + n :] = rng.uniform(
        [0.95, 0.90, 0.96, 0.85], [1.05, 1.10, 1.04, 1.15], (n, 4)
    )
    return cases, factors, bank, n


def inputs():
    t = np.arange(6 * HZ) / HZ
    theta = np.argsort(PARAMS["tendon_order"]) * np.pi / 3
    phase = 2 * np.pi * t[:, None] / 3
    envelope = np.sin(np.pi * t[:, None] / 6) ** 2
    probes = {
        "release": np.zeros((len(t), 6)),
        "preload": np.ones((len(t), 6)),
        "spiral": 0.5 + 6 * envelope * np.maximum(0, np.cos(phase - theta)) ** 3,
    }
    for i in range(6):
        probes["pull" + str(i)] = 0.1 + 6 * envelope * np.eye(6)[i]
    # Fixed cross-axis test with reversal and a final two-second unload.
    s = np.arange(8 * HZ) / HZ
    test = np.zeros((len(s), 6))
    for i, start in [(1, 0), (4, 3)]:
        test[:, i] = 5 * np.maximum(0, 1 - abs(s - start - 1.5) / 1.5)
    return probes, test


def run_bank(out):
    cases, factors, bank, n = experiments(449)
    probes, test = inputs()
    info = dict(spec=cases, factors=factors, bank=bank, n=n)
    for mode in ("full", "relaxed"):
        batch = jax.jit(
            jax.vmap(
                lambda spec, f, u: one(spec, f, u, test, mode), in_axes=(0, 0, None)
            )
        )
        count = len(cases) if mode == "full" else bank
        for name, probe in probes.items():
            start = time.perf_counter()
            result = jax.device_get(batch(cases[:count], factors[:count], probe))
            print(
                mode,
                name,
                round(time.perf_counter() - start, 2),
                "s, max ratio",
                result["rho"].max(),
                flush=True,
            )
            if mode == "relaxed":
                result = {key: result[key] for key in ("shape", "future")}
            np.savez_compressed(out / f"{mode}-{name}.npz", **result)
    np.savez(out / "inputs.npz", **info, **probes, test=test)


def run_yield(out):
    # Independent matched fixtures at each amplitude. Both unknowns are shared across trials.
    grid = np.array(
        [(y, r) for y in np.linspace(0.8, 1.2, 21) for r in np.linspace(0.6, 1.4, 9)]
    )
    rng = np.random.default_rng(144)
    tests = rng.uniform([0.82, 0.65], [1.18, 1.35], size=(160, 2))
    params = np.vstack([grid, tests])
    factors = np.column_stack([params, np.ones_like(params)])
    levels = np.array([15, 18, 21, 23, 25, 27, 29, 31, 33, 35])

    @jax.jit
    @jax.vmap
    def generate(f, peak):
        c = parameters(*f)
        state = fixture(j.array([0.7, peak, 17.0, 2.0, 1.8, 0.0]), c)
        (after, flow, _), poses = rollout(state, j.zeros((12 * HZ, 6)), c)
        return dict(rest=k.log(state[1]), poses=poses, flow=flow, end=k.log(after[1]))

    results = []
    for level in levels:
        result = jax.device_get(generate(factors, np.full(len(factors), float(level))))
        print(
            level,
            "largest initial set deg",
            np.degrees(abs(result["rest"]).max()),
            flush=True,
        )
        results.append(result)
    arrays = {key: np.stack([r[key] for r in results]) for key in results[0]}
    np.savez_compressed(
        out / "yield.npz", params=params, bank=len(grid), levels=levels, **arrays
    )


def parity():
    # Validate against the independent reference integrator including folding and plasticity.
    robot = OverdampedSpiRob(**PARAMS, substeps=4)
    step = jax.jit(lambda s, f: k.advance(s, f, DT, C)[0])
    state = blank()
    maximum = 0.0
    for i in range(24):
        f = np.eye(6)[1 if i < 16 else 4] * (42 if i < 16 else 9)
        robot.advance_frame(np.tile(f, (HZ, 1)))
        for _ in range(HZ):
            state = step(state, f)
        m = robot.material
        for a, b in zip(
            state,
            (
                robot.rotation,
                m.reference,
                m.strain,
                m.z,
                m.softening_history,
                robot.previous_closure,
                robot.stop_memory,
                m.sliding_direction,
            ),
        ):
            maximum = max(maximum, float(np.max(abs(np.array(a) - b))))
    assert maximum < 1e-7 and np.max(abs(robot.material.reference[:, :3])) > 1e-5, (
        maximum
    )
    print("reference parity max absolute", maximum, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["bank", "yield", "parity"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print(jax.devices(), flush=True)
    start = time.perf_counter()
    if args.study == "parity":
        parity()
    elif args.study == "bank":
        run_bank(args.output)
    else:
        run_yield(args.output)
    metadata = dict(
        jax=jax.__version__,
        numpy=np.__version__,
        device=str(jax.devices()[0]),
        sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
        seconds=time.perf_counter() - start,
    )
    (args.output / (args.study + ".json")).write_text(json.dumps(metadata, indent=2))
    print(metadata, flush=True)
