"""Batched two-Maxwell radial-plastic replay for Case 12 and Case 13."""

import jax
import jax.numpy as j
import numpy as np

from solvers.overdamped import OverdampedSpiRob


def constants(params):
    """Use the reference solver to construct all spatial profiles and guide geometry."""
    plant = OverdampedSpiRob(**dict(params, output_hz=60), substeps=4)
    m = plant.material
    fields = (
        "k",
        "weight",
        "distal_weight",
        "link_vectors",
        "parent_guides",
        "child_guides",
        "fold_limit",
        "fold_stiffness",
        "breakaway_lever",
        "fold_transient_ratio",
        "tendon_gains",
    )
    c = {name: getattr(plant, name) for name in fields}
    contact = plant.presliding
    if contact is not None:
        c["presliding"] = dict(
            gains=contact.gains,
            start=contact.start,
            end=contact.end,
            stiffness=contact.stiffness,
            lever=contact.lever,
            preload=contact.preload,
        )
    for name in (
        "ratios",
        "yield_angle",
        "bend_flow_exponent",
        "bend_yield_spread",
        "plastic_exponent",
        "softening_max",
        "normalized_aspect",
        "bend_memory_scale",
        "sliding_threshold_ratio",
    ):
        c[name] = getattr(m, name)
    c.update(
        inv_tau=-np.log(m.decay) * 240,
        rate=-np.log1p(-m.flow_scale) * 240,
        fold_tau=params["relaxation_time_s"],
        damping=params["damping_time_s"],
    )
    return c


def product(p, q):
    v, w = p[..., :3], p[..., 3:]
    u, s = q[..., :3], q[..., 3:]
    return j.concatenate(
        (w * u + s * v + j.cross(v, u), w * s - j.sum(v * u, axis=-1, keepdims=True)),
        axis=-1,
    )


def inverse(q):
    return q * j.array([-1.0, -1.0, -1.0, 1.0])


def rotate(q, v):
    cross = j.cross(q[..., :3], v)
    return v + 2 * (q[..., 3:] * cross + j.cross(q[..., :3], cross))


def exp(v):
    a = j.linalg.norm(v, axis=-1, keepdims=True)
    return j.concatenate((0.5 * j.sinc(a / (2 * j.pi)) * v, j.cos(a / 2)), axis=-1)


def log(q):
    q = j.where(q[..., 3:] < 0, -q, q)
    n = j.linalg.norm(q[..., :3], axis=-1, keepdims=True)
    return q[..., :3] * j.where(
        n > 1e-12, 2 * j.arctan2(n, q[..., 3:]) / j.maximum(n, 1e-30), 2.0
    )


def kinematics(q, c):
    orient = j.concatenate((j.array([[0.0, 0.0, 0.0, 1.0]]), q))
    # Same parallel prefix order as OverdampedSpiRob.update_kinematics.
    for width in (1, 2, 4, 8, 16):
        orient = orient.at[width:].set(product(orient[:-width], orient[width:]))
    vectors = rotate(orient, c["link_vectors"])
    ends = j.cumsum(vectors, axis=0)
    return orient, ends, ends - vectors / 2


def initial_state(q, c=None):
    joints = len(q)
    # In Case 13, append the two local contact moments to the slip signs.
    columns = 4 if c is not None and "presliding" in c else 2
    # Relaxed material prior at the reconstructed joint rotations.
    return (
        q,
        q,
        j.zeros((joints, 3)),
        j.zeros((2, joints, 3)),
        j.zeros(joints),
        j.zeros(joints),
        j.zeros(joints),
        j.zeros((joints, columns)),
    )


def advance(state, forces_n, dt, c):
    q, ref, strain, z, soft_history, old_closure, stop_history, slip = state
    orient, ends, centers = kinematics(q, c)
    forces = forces_n * c["tendon_gains"]
    contact = c.get("presliding")
    if contact is not None:
        u = j.clip(
            (j.max(forces_n) - contact["start"]) / (contact["end"] - contact["start"]),
            0.0,
            1.0,
        )
        mix = u * u * (3 - 2 * u)
        forces = (1 - mix) * forces_n * contact["gains"] + mix * forces
    weighted = centers * c["weight"][:, None]
    lever = j.cumsum(weighted[::-1], axis=0)[::-1][1:] - c["distal_weight"] * ends[:-1]
    gravity = j.stack((-lever[:, 1], lever[:, 0], j.zeros(len(q))), axis=1)
    span = rotate(inverse(q)[:, None], c["parent_guides"]) - c["child_guides"]
    direction = span / j.maximum(j.linalg.norm(span, axis=2, keepdims=True), 1e-12)
    moment = j.einsum("jta,t->ja", j.cross(c["child_guides"], direction), forces)
    moment += rotate(inverse(orient[1:]), gravity)
    parent_z = rotate(inverse(q), j.array([0.0, 0.0, 1.0]))
    axis = j.stack((parent_z[:, 1], -parent_z[:, 0]), axis=1)
    sine = j.linalg.norm(axis, axis=1)
    closure = j.maximum(j.arctan2(sine, parent_z[:, 2]) - c["fold_limit"], 0.0)
    x = dt / c["fold_tau"]
    stop_history = j.where(
        closure > 0,
        j.exp(-x) * stop_history - j.expm1(-x) / x * (closure - old_closure),
        0.0,
    )
    torque = c["fold_stiffness"] * j.maximum(
        closure + c["fold_transient_ratio"] * stop_history, 0.0
    )
    moment = moment.at[:, :2].add(-axis * (torque / j.maximum(sine, 1e-12))[:, None])

    threshold = c["yield_angle"]
    flow = -j.expm1(-dt * c["rate"])
    excess = j.maximum(j.abs(strain) - threshold, 0.0)
    increment = j.sign(strain) * j.minimum(
        excess, flow * threshold * (excess / threshold) ** c["plastic_exponent"]
    )
    radius = j.linalg.norm(strain[:, :2], axis=1, keepdims=True)
    local = threshold[:, :1] * (1 + c["bend_yield_spread"] * j.array([-1.0, 1.0]))
    beyond = j.maximum(radius - local, 0.0)
    step = j.minimum(
        beyond, flow[:, :1] * local * (beyond / local) ** c["bend_flow_exponent"]
    ).mean(1)
    increment = increment.at[:, :2].set(
        strain[:, :2] * (step[:, None] / j.maximum(radius, 1e-15))
    )
    ref = product(ref, exp(increment))
    e0 = log(product(inverse(ref), q))
    scaled = dt * c["inv_tau"]
    decay = j.exp(-scaled)
    gain = -j.expm1(-scaled) / scaled

    def branches(values):
        result = j.einsum("b,bja->ja", c["ratios"], values)
        return result.at[:, :2].multiply(c["bend_memory_scale"])

    restoring = c["k"] * (e0 + branches(decay * z + gain * (e0 - strain)))
    compliance = 1 / (c["k"] * (c["damping"] / dt + 1 + branches(gain)))
    soft_history = j.maximum(
        soft_history, j.linalg.norm(log(q)[:, :2], axis=1) * c["normalized_aspect"]
    )
    loss = -c["softening_max"] * j.expm1(-soft_history)
    lost = c["k"][:, :2] * loss[:, None]
    net = (moment - restoring).at[:, :2].add(lost * e0[:, :2])
    compliance = compliance.at[:, :2].divide(1 - compliance[:, :2] * lost)
    compression = j.maximum(direction[:, :, 2] @ forces, 0.0)
    bound = (c["breakaway_lever"] * compression)[:, None] * j.where(
        net[:, :2] * slip[:, :2] > 0, c["sliding_threshold_ratio"], 1.0
    )
    sliding = j.clip(net[:, :2], -bound, bound)
    history = j.sign(net[:, :2] - sliding)
    if contact is not None:
        limit = (contact["lever"] * j.hypot(compression, contact["preload"]))[:, None]
        a = compliance[:, :2] * contact["stiffness"]
        trial = (slip[:, 2:] + a * net[:, :2]) / (1 + a)
        norm = j.linalg.norm(trial, axis=1, keepdims=True)
        resisted = trial * j.minimum(1.0, limit / j.maximum(norm, 1e-15))
        sliding = (1 - mix) * resisted + mix * sliding
        history = j.concatenate((history, sliding), axis=1)
    bend = net[:, :2] - sliding
    q = product(q, exp(compliance * net.at[:, :2].set(bend)))
    q /= j.linalg.norm(q, axis=1, keepdims=True)
    new_strain = log(product(inverse(ref), q))
    return (
        q,
        ref,
        new_strain,
        decay * z + gain * (new_strain - strain),
        soft_history,
        closure,
        stop_history,
        history,
    )


def simulate(c, initial, inputs, indices):
    """One scan per recording. Interpolate loads inside every recorded interval."""

    def frame(state, sample):
        previous, current, dt, steps = sample

        def substep(i, carry):
            forces = previous + (current - previous) * ((i + 1) / steps)
            return advance(carry, forces, dt / steps, c)

        state = jax.lax.fori_loop(0, steps, substep, state)
        orient, ends, _ = kinematics(state[0], c)
        return state, (ends[indices] * 1000, orient[indices])

    return jax.lax.scan(frame, initial_state(initial, c), inputs)[1]
