"""Test inserting an inferred rest bend into the original nonlinear twin."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.spatial.transform import Rotation

from protocol import PREFIX, CYCLE
from twin import measured_loads, SECTIONS, TO_MATERIAL, MODEL_TO_BASE_YAW
from study import plant, set_reference, rotation_log


def score(policy):
    data = np.load("reconstruction.npz")
    offsets = np.loadtxt("cycle-estimates.csv", delimiter=",", skiprows=1)[
        :, 7:13
    ].reshape(-1, 3, 2)
    tip = data["markers"][:, -1]
    t, blocks = measured_loads()
    arm = plant()
    yaw = Rotation.from_euler("z", MODEL_TO_BASE_YAW)
    errors = []
    for i, (end, block) in enumerate(zip(t, blocks)):
        start = end - 0.5
        if start >= PREFIX + 6 * CYCLE:
            break
        if start >= PREFIX + 2 * CYCLE:
            if (start - PREFIX) % CYCLE == 0:
                cycle = int((start - PREFIX) / CYCLE)
                if policy == "adaptive" or (policy == "fixed" and cycle == 2):
                    # Set section means, preserving within-section variation and twist.
                    local = np.degrees(
                        TO_MATERIAL.apply(rotation_log(arm.material.reference))
                    )
                    for s, target in zip(SECTIONS, offsets[cycle - 1]):
                        local[s, :2] += target - local[s, :2].mean(0)
                    set_reference(arm, TO_MATERIAL.inv().apply(np.radians(local)))
                anchor_model = arm.ends[-1].copy()
                anchor_tip = tip[i - 1]
            arm.advance_frame(block)
            forecast = anchor_tip + 1000 * yaw.apply(arm.ends[-1] - anchor_model)
            errors.append(forecast - tip[i])
        else:
            arm.advance_frame(block)
    d = np.array(errors).reshape(4, 48, 3)
    return (
        policy,
        np.sqrt(np.sum(d**2, axis=2).mean(axis=1)),
        np.sqrt(np.sum(d**2, axis=2).mean()),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(score, ["zero", "fixed", "adaptive"]):
            print(*result)
