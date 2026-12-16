"""JAX reference implementation of shared constitutive corrections for Case 13."""

import jax
import jax.numpy as j
from fitting.arm_v2_model import advance, initial_state, inverse, kinematics, rotate


def features(bend, z, maximum, station, compression):
    """All scalar inputs are invariant to rotations of the local bending axes."""
    radius = j.linalg.norm(bend, axis=-1)
    avg = z[:, :, :2].mean(0)
    projected = (avg * bend).sum(-1) / (radius + 0.01)
    x = j.stack(
        (
            (compression - 6.0) / 12.0,
            radius / 0.12,
            maximum / 0.12,
            projected / 0.04,
            j.linalg.norm(avg, axis=-1) / 0.04,
        ),
        axis=-1,
    )
    return j.column_stack((2 * station - 1, x / j.sqrt(1 + x * x)))


def multipliers(inputs, theta, nonlinear):
    weights = theta[:21].reshape(3, 7)
    layer = inputs @ weights[:, :6].T + weights[:, 6]
    layer = j.where(nonlinear, j.tanh(layer), layer)
    output = theta[21:].reshape(3, 4)
    logits = layer @ output[:, :3].T + output[:, 3]
    return 1 + j.array([0.60, 0.80, 0.65]) * logits / j.sqrt(1 + logits**2)


def pressure(q, load, c):
    p = c["presliding"]
    u = j.clip((load.max() - p["start"]) / (p["end"] - p["start"]), 0, 1)
    blend = u * u * (3 - 2 * u)
    forces = load * ((1 - blend) * p["gains"] + blend * c["tendon_gains"])
    span = rotate(inverse(q)[:, None], c["parent_guides"]) - c["child_guides"]
    direction = span / j.maximum(j.linalg.norm(span, axis=2, keepdims=True), 1e-12)
    return j.maximum(direction[:, :, 2] @ forces, 0.0)


def simulate(c, initial, inputs, indices, theta, nonlinear):
    """Drop-in extension of fitting.arm_v2_model.simulate with a peak state."""
    station = j.cumsum(j.linalg.norm(c["link_vectors"][:-1], axis=-1))
    station = (station - station[0]) / (station[-1] - station[0])

    def frame(state, sample):
        previous, current, dt, steps = sample

        def substep(i, carry):
            s, maximum = carry
            load = previous + (current - previous) * ((i + 1) / steps)
            bend = s[2][:, :2]
            maximum = j.maximum(maximum, j.linalg.norm(bend, axis=1))
            x = features(bend, s[3], maximum, station, pressure(s[0], load, c))
            gain = multipliers(x, theta, nonlinear)
            # Scale equilibrium bending only. Cancel that scale in dashpot
            # and Maxwell coefficients so the three channels are independent.
            unit = j.ones_like(c["k"])
            elastic = unit.at[:, :2].set(gain[:, :1])
            local = dict(
                c,
                k=c["k"] * elastic,
                damping=c["damping"] / elastic,
                bend_memory_scale=c["bend_memory_scale"] * gain[:, 1:2] / gain[:, 0:1],
                yield_angle=c["yield_angle"] * unit.at[:, :2].set(gain[:, 2:3]),
            )
            return advance(s, load, dt / steps, local), maximum

        state = jax.lax.fori_loop(0, steps, substep, state)
        orient, ends, _ = kinematics(state[0][0], c)
        return state, (ends[indices] * 1000, orient[indices])

    return jax.lax.scan(
        frame, (initial_state(initial, c), j.zeros(len(initial))), inputs
    )[1]
