"""Replay recorded policies, then test a common, unused reversal. Simulation only.

Run after panel_trials.py with its output directory and task name. No fitting,
observer update, policy selection or access to hardware occurs here.
"""

import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as j
import numpy as np

import control as ctrl
import kernel as k
import loop as l
import simulate as s
from tendon import pulse


def reversal():
    t = np.arange(8 * s.HZ) / s.HZ
    u = np.zeros((len(t), 6))
    for slot, channel in enumerate(l.ORDER[[0, 3]]):
        u[:, channel] = 5 * np.maximum(0, 1 - abs(t - 3 * slot - 1.5) / 1.5)
    return u


@jax.jit
@jax.vmap
def settle(state, f):
    st, _, _ = pulse(state, l.model(f), j.zeros(6), 0, 180)
    return st, k.log(st[1]), l.observe(st)


def run(folder, task):
    archive = folder / f"single-{task}.npz"
    with np.load(archive) as a:
        data = dict(a)
    check = hashlib.sha256(s.CONFIG.read_bytes()).hexdigest()
    assert check == data["fit_sha256"].item()
    assert not data["u2"].any()
    ids = data["ids"]
    n, m = l.N, len(data["policies"])
    assert ids.shape == (4, m * n)
    assert np.isin(ids, data["allowed"]).all()
    # The target is made by the same nominal pulse as control.targets().
    # The zero-target trajectory starts at straight relaxed equilibrium.
    targets = np.array([0, 20, 23])
    which = np.zeros(n, dtype=int) if task == "home" else 1 + np.arange(n) % 2
    f = np.vstack((ctrl.repeat(data["f"], m), np.ones((len(targets), 5))))
    u = np.vstack((ctrl.repeat(data["u"], m), l.ACT[targets]))
    blank = jax.vmap(lambda _: s.blank())(j.asarray(u))
    state, row = l.play(blank, f, u)
    target = jax.tree.map(lambda x: x[-len(targets) :], state)
    np.testing.assert_allclose(row["rest"][: m * n], data["rest"][0], atol=1e-9, rtol=0)
    for i, act in enumerate(ids):
        # Extra rows keep this batch shape fixed. Restore the target copies
        # immediately before the final 180 s release.
        state, row = l.play(
            state, f, np.vstack((l.ACT[act], np.zeros((len(targets), 6))))
        )
        np.testing.assert_allclose(
            row["rest"][: m * n], data["rest"][i + 1], atol=1e-9, rtol=0
        )
        print(task, "verified slot", i + 1, flush=True)
    state = ctrl.join(jax.tree.map(lambda x: x[: m * n], state), target)
    state, rest, initial = settle(state, f)
    np.testing.assert_allclose(rest[: m * n], data["final_rest"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(initial[: m * n], data["final_pose"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(rest[m * n :][which], data["goal"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        initial[m * n :][which, -1], data["tip_target"], atol=1e-8, rtol=0
    )
    u = reversal()

    def probe(st, factors):
        (_, travel, rho), poses = s.rollout(st, j.asarray(u), l.model(factors))
        return travel, rho, poses[:, -1]

    travel, rho, tip = jax.device_get(jax.jit(jax.vmap(probe))(state, f))
    assert tip.shape == (m * n + 3, 40, 6) and np.isfinite(tip).all()
    dest = folder / f"diagnostic-{task}.npz"
    np.savez_compressed(
        dest,
        which=which,
        initial=initial[:, -1],
        tip=tip,
        travel=travel,
        rho=rho,
        command=u,
        policies=data["policies"],
        fit_sha256=check,
        source_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
    )
    print(
        task,
        "saved",
        dest.name,
        "max flow",
        travel.max(),
        "peak ratio",
        rho.max(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("task", choices=["home", "program"])
    args = p.parse_args()
    print(jax.devices(), flush=True)
    run(args.folder, args.task)
