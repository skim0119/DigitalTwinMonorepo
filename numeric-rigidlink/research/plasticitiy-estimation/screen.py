"""Check selected trajectories and compare material laws on identical applied inputs."""

from pathlib import Path
import sys
import numpy as np
import jax
import jax.numpy as j
import counterfactual as cf
import simulate as s
import loop as l


def screen(root, task):
    with np.load(root / f"tc-{task}-capped.npz") as src:
        cmd = src["act"][src["ids"]]
        actions = np.concatenate(
            (
                np.tile(src["u"], (8, 1))[None],
                np.concatenate([cmd, cmd[:, : l.N], cmd[:, : l.N]], 1),
            )
        )
        f = np.tile(src["f"], (8, 1))
        truth = src["final_rest"]
        truth_tip = src["final_poses"]
    law = np.repeat([0] * 6 + [1, 2], l.N)
    state = jax.vmap(lambda _: s.blank())(j.asarray(law))
    results = []
    for i, command in enumerate(actions):
        state, row = cf.replay(state, f, law, command)
        results.append(jax.device_get(row))
        print(i, "min spacing ratios", row["ratio"].reshape(8, -1).min(1), flush=True)
    poses, travel, final = jax.device_get(cf.tail(state, f, law))
    np.testing.assert_allclose(final[: len(truth), -1], truth, atol=1.0e-8)
    np.testing.assert_allclose(poses[: len(truth)], truth_tip, atol=1.0e-6)
    out = dict(poses=poses, travel=travel, final=final, actions=actions, law=law)
    for key in ("ratio", "rot", "curve", "path"):
        a = np.stack([r[key] for r in results])
        if key == "curve":
            a = a[:, : l.N]
        if key == "path":
            a = a.sum(2)
        out[key] = a
    np.savez_compressed(root / f"tc-{task}-screen.npz", **out)


if __name__ == "__main__":
    screen(Path(sys.argv[2]), sys.argv[1])
