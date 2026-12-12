"""Controlled counterbending and adverse model checks, entirely in simulation."""

import argparse
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

import evaluate as ev
import simulate as s
import kernel as k

HZ, DT = s.HZ, s.DT
READ = j.zeros((6 * HZ, 6))
STRAIGHT = j.asarray(s.IDENTITY)
DURATION = 21
CAP = np.radians(30.0)


def ramp(t):
    return j.clip(j.minimum(t, 18 - t) / 3, 0, 1)


def plan(p, theta):
    """Scalar inverse on the estimated bend axis. Clamp at 30 degrees."""
    c = s.parameters(*theta, 1.0, 1.0)
    magnitude = j.linalg.norm(p[:, :2], axis=-1, keepdims=True)
    y = c["yield_angle"][:, :1] * (1 + c["bend_yield_spread"] * j.array([-1.0, 1.0]))
    gain = -j.expm1(-DT * c["rate"][:, :1])

    def solve(_, bounds):
        lo, hi = bounds
        peak = (lo + hi) / 2

        def flow(i, r):
            e = r + peak * ramp(i * DT)
            d = j.maximum(e - y, 0.0)
            return r - j.minimum(d, gain * y * (d / y) ** c["bend_flow_exponent"]).mean(
                1, keepdims=True
            )

        residual = jax.lax.fori_loop(0, DURATION * HZ, flow, magnitude)
        return j.where(residual > 0, peak, lo), j.where(residual > 0, hi, peak)

    _, peak = jax.lax.fori_loop(
        0, 13, solve, (j.zeros_like(magnitude), j.full_like(magnitude, CAP))
    )
    return -p * j.where(
        magnitude >= np.radians(0.25), peak / j.maximum(magnitude, 1.0e-12), 0
    )


def prescribed(state, c, target):
    def step(i, carry):
        state, path = carry
        q = k.exp(target * ramp((i + 1) * DT))
        state, change = k.advance(state, j.zeros(6), DT, c, prescribed=q)
        return state, path + j.linalg.norm(change, axis=-1)

    return jax.lax.fori_loop(0, DURATION * HZ, step, (state, j.zeros(19)))


def read(spec, theta):
    c = s.parameters(*theta, 1.0, 1.0)
    start = s.fixture(spec, c)
    (after, flow, _), pose = s.rollout(start, READ, c)
    return after, flow, pose


def apply(state, theta, target):
    c = s.parameters(*theta, 1.0, 1.0)
    after, path = prescribed(state, c, target)
    (final, extra, _), obs = s.rollout(after, READ, c)
    return k.log(final[1]), path, extra, obs[:, -1]


def estimate(path, obs, rng):
    with np.load(path / "full-release.npz") as lib:
        x = ev.features(lib["shape"][:768])
        p = lib["rest"][:768].reshape(768, -1)
    y = ev.features(obs) + rng.standard_normal((len(obs), x.shape[-1]))
    y -= x.mean(0)
    x -= x.mean(0)
    w = ev.normalize(ev.scores(y, x))
    a = np.linalg.solve(x.T @ x + 767 * np.eye(x.shape[1]), y.T).T @ x.T + 1 / 768
    return (w @ p).reshape(-1, 19, 3), (a @ p).reshape(-1, 19, 3)


def reset(path):
    if not (path / "calibration_cases.npz").exists():
        ev.calibration(path)
    with (
        np.load(path / "yield.npz") as grid,
        np.load(path / "calibration_cases.npz") as results,
    ):
        theta = grid["params"][int(grid["bank"]) :]
        inferred = results["25+29_estimate"]
        high = results["35+35_estimate"]
        low = results["18+18_estimate"]
        moderate = results["27+27_estimate"]
        rate_pair = results["27+35_estimate"]
    spec = s.experiments(981)[0][: len(theta)]
    state, flow, pose = jax.jit(jax.vmap(read))(spec, theta)
    assert flow.max() == 0
    p = jax.vmap(k.log)(state[1])
    bayes, linear = estimate(path, pose, np.random.default_rng(982))
    noisy = (
        np.asarray(pose)
        + np.random.default_rng(982).standard_normal(pose.shape) * ev.SIGMA
    )
    direction = noisy[:, :, -1, 3:5].mean(1)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1.0e-12)
    with np.load(path / "full-release.npz") as lib:
        typical = np.linalg.norm(lib["rest"][:768], axis=-1).mean(0)
    simple = np.zeros_like(linear)
    simple[:, :, :2] = direction[:, None] * typical[None, :, None]
    out = dict(
        rest=p,
        theta=theta,
        spec=spec,
        linear=linear,
        bayes=bayes,
        simple=simple,
        readout=noisy,
        inferred=inferred,
    )
    planner = jax.jit(jax.vmap(plan))
    action = jax.jit(jax.vmap(apply))
    for tag, estimate_p, estimate_theta in [
        ("straight", j.zeros_like(p), theta),
        ("direction", simple, inferred),
        ("nominal", linear, j.ones_like(theta)),
        ("low", linear, low),
        ("moderate", linear, moderate),
        ("rate_pair", linear, rate_pair),
        ("high", linear, high),
        ("calibrated", linear, inferred),
        ("library", bayes, inferred),
        ("known_theta", linear, theta),
        ("known_p", p, inferred),
        ("oracle", p, theta),
    ]:
        target = planner(estimate_p, estimate_theta)
        final, pathlength, extra, poses = action(state, theta, target)
        assert extra.max() == 0
        out.update(
            {
                tag + "_final": final,
                tag + "_path": pathlength,
                tag + "_poses": poses,
                tag + "_input": target,
            }
        )
        print(tag, ev.rms(ev.mse_vector(np.degrees(final))), flush=True)
    np.testing.assert_allclose(out["straight_final"], p, atol=1e-12)
    np.savez_compressed(path / "reset.npz", **jax.device_get(out))


def controls(path):
    # Same test histories as the nominal experiment, with alternative material laws.
    spec = s.experiments(449)[0][768:960]
    _, test = s.inputs()

    @jax.jit
    @jax.vmap
    def run(spec, rate, tau):
        c = s.parameters(1.0, rate, 1.0, 1.0)
        c["inv_tau"] = c["inv_tau"] / tau
        st = s.fixture(spec, c)
        (after, pathlength, _), obs = s.rollout(st, READ, c)
        (_, _, _), future = s.rollout(after, test, c)
        return k.log(st[1]), obs, pathlength, future

    out = {}
    for tag, rate, tau in [
        ("same", 1.0, 1.0),
        ("null", 0.0, 1.0),
        ("mid", 0.0, 1.5),
        ("slow", 0.0, 4.0),
        ("long", 1.0, 4.0),
    ]:
        p, pose, flow, pred = run(
            spec, np.full(len(spec), rate), np.full(len(spec), tau)
        )
        assert flow.max() == 0
        bayes, linear = estimate(path, pose, np.random.default_rng(2026))
        out.update(
            {
                tag + "_rest": p,
                tag + "_poses": pose,
                tag + "_future": pred,
                tag + "_bayes": bayes,
                tag + "_linear": linear,
            }
        )
        print(tag, ev.rms(ev.mse_vector(np.degrees(linear - p))), flush=True)
    np.savez_compressed(path / "controls.npz", **jax.device_get(out))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", choices=["reset", "controls"])
    cli.add_argument("path", type=Path)
    opts = cli.parse_args()
    print(jax.devices(), flush=True)
    {"reset": reset, "controls": controls}[opts.study](opts.path)
