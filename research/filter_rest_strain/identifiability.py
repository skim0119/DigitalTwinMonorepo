"""Check marker sensitivity and bias from an unmodeled initial Maxwell history."""

import numpy as np

from study import (
    STATIONS,
    ZERO,
    condition,
    constant,
    plant,
    probe_sequence,
    replay,
    sensitivities,
)


def main():
    truth = [0.5, -0.4, 2.1, -2.8]
    for name, blocks in [
        ("unload", [constant(ZERO, 0.5)] * 8),
        ("probe", probe_sequence()),
    ]:
        mean, jac = sensitivities(blocks, STATIONS)
        for markers in (slice(-1, None), slice(None)):
            h = jac[:, markers].reshape(-1, 4)
            print(
                name,
                h.shape[0],
                "scalar observations, singular values mm/deg",
                np.linalg.svd(h, compute_uv=False),
            )
        # Conditioning on the nominal noiseless trajectory must preserve zero.
        estimates, _ = condition(mean, jac, mean, 0.5)
        np.testing.assert_array_equal(estimates, 0)
        perturbed = plant()
        profile = np.linspace(0, 1, len(perturbed.rotation)) ** 3
        perturbed.material.z[1, :, 0] = np.radians(0.1) * profile
        memory_column = (replay(perturbed, blocks, STATIONS) - mean) / 0.1
        augmented = np.concatenate((jac, memory_column[..., None]), axis=-1)
        for memory_deg in (0, 1):
            arm = plant(truth)
            arm.material.z[1, :, 0] = np.radians(memory_deg) * profile
            poses = replay(arm, blocks, STATIONS)
            errors = []
            joint_errors = []
            for seed in range(32):
                noise = np.random.default_rng(seed).normal(0, 0.5, poses.shape)
                est, _ = condition(mean, jac, poses + noise, 0.5)
                errors.append(est[-1] - truth)
                joint, _ = condition(mean, augmented, poses + noise, 0.5)
                joint_errors.append(joint[-1] - [*truth, memory_deg])
            print(
                name,
                "distal branch memory deg",
                memory_deg,
                "coefficient RMSE deg",
                np.sqrt(np.mean(np.square(errors), axis=0)),
                "joint rest + memory RMSE deg",
                np.sqrt(np.mean(np.square(joint_errors), axis=0)),
            )


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
