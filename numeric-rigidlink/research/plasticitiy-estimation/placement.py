"""Counterfactual readout placement with a fixed three-pose budget.

Use this exploratory follow-up after the main reset study. Keep link indices
2 and 19 fixed. Exclude index 18, which is only 0.40 mm from the tip.
"""

from pathlib import Path
import argparse
import json
import jax
import jax.numpy as j
import numpy as np
import simulate as s
import kernel as k
import evaluate as ev
import interventions as iv


def observe(spec, theta):
    c = s.parameters(*theta, 1.0, 1.0)
    start = s.fixture(spec, c)
    (after, flow, _), pose = s.rollout(start, iv.READ, c, stations=j.arange(20))
    return after, flow, pose


def library(path):
    spec = s.experiments(449)[0][:768]
    state, flow, poses = jax.jit(jax.vmap(observe))(spec, np.ones((768, 2)))
    assert flow.max() == 0
    p = jax.vmap(k.log)(state[1])
    # Compare the original sensor layout before any new sensor experiment.
    with np.load(path / "full-release.npz") as ref:
        np.testing.assert_allclose(
            poses[:, :, [2, 10, 19]], ref["shape"][:768], atol=1e-9
        )
        np.testing.assert_allclose(p, ref["rest"][:768], atol=1e-11)
    np.savez_compressed(path / "all_links.npz", poses=poses, rest=p)


def affine_map(poses, rest, middle):
    # Expected affine prediction risk from the design library only.
    x = ev.features(poses[:, :, [2, middle, 19]])
    mean = x.mean(0)
    x -= mean
    p = rest.reshape(len(x), -1)
    target = p.mean(0)
    t = p - target
    a = np.linalg.solve(x.T @ x + (len(x) - 1) * np.eye(x.shape[1]), x.T @ t)
    e = t - x @ a
    loss = (e**2).sum() / (len(x) - 1) + (a**2).sum()
    return np.degrees(np.sqrt(loss / 19)), mean, target, a


def run(path, fresh=False):
    with np.load(path / "all_links.npz") as bank:
        poses, rest = bank["poses"], bank["rest"]
    candidates = range(3, 18)
    models = {i: affine_map(poses, rest, i) for i in candidates}
    design = {i: m[0] for i, m in models.items()}
    chosen = min(design, key=design.get)
    print("Library risks and selected index", design, chosen, flush=True)
    # Regenerate the independent intervention cohort. Use the same noise per slot.
    with np.load(path / "reset.npz") as h:
        spec, theta, inferred = h["spec"], h["theta"], h["inferred"]
        before = h["rest"]
        old = h["calibrated_final"]
        base = h["linear"]
    if fresh:
        spec = s.experiments(87734)[0][: len(theta)]
    state, flow, allposes = jax.jit(jax.vmap(observe))(spec, theta)
    if fresh:
        before = np.asarray(jax.vmap(k.log)(state[1]))
    assert flow.max() == 0
    allposes = np.array(allposes)
    rng = np.random.default_rng(87735 if fresh else 982)
    noise = rng.standard_normal((len(spec), 30, 3, 6)) * ev.SIGMA
    planner = jax.jit(jax.vmap(iv.plan))
    action = jax.jit(jax.vmap(iv.apply))
    summary = dict(design=design, chosen=chosen)
    stored = dict(rest=before)
    scores = {}
    truth = np.linalg.norm(before, axis=-1)
    nonzero = truth.max(1) > 1.0e-8
    summary["n_nonzero"] = int(nonzero.sum())
    initial = ev.mse_vector(np.degrees(before))
    for index in dict.fromkeys([10, chosen]):
        _, center, offset, mapping = models[index]
        readout = allposes[:, :, [2, index, 19]] + noise
        est = (offset + (ev.features(readout) - center) @ mapping).reshape(-1, 19, 3)
        cmd = planner(est, inferred)
        final, travel, extra, tip = action(state, theta, cmd)
        assert extra.max() == 0
        final = np.asarray(final)
        if index == 10 and not fresh:
            np.testing.assert_allclose(est, base, atol=1.0e-10)
            np.testing.assert_allclose(final, old, atol=1.0e-9)
        p_error = ev.mse_vector(np.degrees(est - before))
        residual = ev.mse_vector(np.degrees(final))
        where = np.linalg.norm(est, axis=-1).argmax(1)
        correct = (where == truth.argmax(1)) & nonzero
        scores[index] = dict(rest=p_error, residual=residual)
        summary[str(index)] = dict(
            rest=ev.rms(p_error),
            residual=ev.rms(residual),
            correct=int(correct.sum()),
            worse=int((residual > initial + 1.0e-12).sum()),
            improved=int((residual < initial - 1.0e-12).sum()),
            flow=float(np.degrees(travel).sum(1).mean()),
            tip=ev.rms(ev.mse_vector(np.degrees(tip[:, -1:, 3:]))),
        )
        stored.update(
            {
                f"{index}_est": est,
                f"{index}_final": final,
                f"{index}_input": cmd,
                f"{index}_poses": tip,
                f"{index}_path": travel,
            }
        )
    summary["paired_difference"] = {
        key: ev.interval(scores[chosen][key], scores[10][key]) for key in scores[chosen]
    }
    stem = "placement_fresh" if fresh else "placement"
    np.savez_compressed(path / (stem + ".npz"), **jax.device_get(stored))
    result = json.dumps(summary, indent=2)
    (path / (stem + ".json")).write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("path", type=Path)
    opts = cli.parse_args()
    library(opts.path)
    run(opts.path)
    run(opts.path, fresh=True)
