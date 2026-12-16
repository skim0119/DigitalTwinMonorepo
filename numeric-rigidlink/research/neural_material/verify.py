"""Check independent JAX and C++ rollouts, including the unmodified solver."""

import argparse
import json
from pathlib import Path
import numpy as np
import jax
from scipy.spatial.transform import Rotation
from fitting.arm_v2_model import constants, simulate as original, rotate, product
from engine import PARAMS, Trial
from law import simulate


def compare(data, weights, names):
    jax.config.update("jax_enable_x64", True)
    c = constants(PARAMS)
    nn = jax.jit(simulate)
    frozen = jax.jit(original)
    if weights:
        cfg = [json.loads(file.read_text()) for file in weights]
    else:
        cfg = [
            dict(law=k, weights=np.random.default_rng(113).normal(0, 0.3, 33))
            for k in ["affine", "neural"]
        ]
    for name in names:
        t = Trial(data, name)
        initial = t.init[:76].reshape(19, 4)
        markers = t.init[76:90].reshape(2, 7)
        dt = np.diff(t.rows[:, 0])
        inputs = (
            t.rows[:-1, 1:7],
            t.rows[1:, 1:7],
            dt,
            np.ceil(dt * 240).astype(np.int32),
        )
        args = (c, initial, inputs, t.init[-2:].astype(int))
        for model in [dict(law="frozen", weights=np.zeros(33))] + cfg:
            law = model["law"]
            theta = np.asarray(model["weights"])
            if law == "frozen":
                p, q = frozen(*args)
            else:
                p, q = nn(*args, theta, law == "neural")
            xyz = np.asarray(p + rotate(q, markers[:, :3]))
            ori = np.asarray(product(q, markers[:, 3:]))
            _, pred = t.rollout(law, theta)
            dist = np.linalg.norm(xyz - pred[:, :, :3], axis=-1).max()
            error = (
                Rotation.from_quat(ori.reshape(-1, 4)).inv()
                * Rotation.from_quat(pred[:, :, 3:].reshape(-1, 4))
            ).magnitude()
            angle = np.degrees(error.max())
            print(
                name,
                law,
                model.get("seed", ""),
                "max mm",
                dist,
                "max degrees",
                angle,
                flush=True,
            )
            if not (dist < 0.01 and angle < 0.01):
                raise ValueError("Rollout mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("weights", nargs="*", type=Path)
    p.add_argument("--names", nargs="+", default=["run6", "settled"])
    a = p.parse_args()
    compare(a.data, a.weights, a.names)
