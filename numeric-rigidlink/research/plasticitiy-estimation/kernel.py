"""Specialized port of the repository overdamped solver for the fitted arm-v2 law.

Adapted from the local arm-v2 batched fitter. Spatial profiles and spring constants
come from the reference implementation. Compare all eight state fields before use.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import jax.numpy as j
import numpy as np

from solvers.overdamped import OverdampedSpiRob


def constants(params):
    """Use the reference solver to construct all spatial profiles and guide geometry."""
    plant = OverdampedSpiRob(**dict(params, output_hz=60), substeps=4)
    m = plant.material
    if not (
        plant.center_guides
        and m.radial_bend_yield
        and m.bend_yield_spread
        and m.hardening_ratio == 0
        and m.reference_retention == 1
        and not m.transient_yield_fraction
        and not m.isotropic_yield_growth
        and m.yield_metric is None
        and not m.maxwell_total_bend
        and not plant.routing_friction
        and plant.contact is None
        and plant.shear_offset is None
    ):
        raise ValueError("This kernel targets the released arm-v2 material law")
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


def _norm(v, axis, keepdims=False):
    # Choose zero subgradient at the origin. Many radial functions below are
    # locally constant there. A NaN from sqrt would contaminate their JVPs.
    sq = j.sum(v * v, axis=axis, keepdims=keepdims)
    return j.where(sq > 0, j.sqrt(j.where(sq > 0, sq, 1.0)), 0.0)


def exp(v):
    a = _norm(v, axis=-1, keepdims=True)
    return j.concatenate((0.5 * j.sinc(a / (2 * j.pi)) * v, j.cos(a / 2)), axis=-1)


def log(q):
    q = j.where(q[..., 3:] < 0, -q, q)
    n = _norm(q[..., :3], axis=-1, keepdims=True)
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


def initial_state(q):
    joints = len(q)
    # Relaxed material prior at the reconstructed joint rotations.
    return (
        q,
        q,
        j.zeros((joints, 3)),
        j.zeros((2, joints, 3)),
        j.zeros(joints),
        j.zeros(joints),
        j.zeros(joints),
        j.zeros((joints, 2)),
    )


def advance(state, forces_n, dt, c, prescribed=None):
    q, ref, strain, z, soft_history, old_closure, stop_history, slip = state
    orient, ends, centers = kinematics(q, c)
    forces = forces_n * c["tendon_gains"]
    weighted = centers * c["weight"][:, None]
    lever = j.cumsum(weighted[::-1], axis=0)[::-1][1:] - c["distal_weight"] * ends[:-1]
    gravity = j.stack((-lever[:, 1], lever[:, 0], j.zeros(len(q))), axis=1)
    span = rotate(inverse(q)[:, None], c["parent_guides"]) - c["child_guides"]
    direction = span / j.maximum(_norm(span, axis=2, keepdims=True), 1e-12)
    moment = j.einsum("jta,t->ja", j.cross(c["child_guides"], direction), forces)
    moment += rotate(inverse(orient[1:]), gravity)
    parent_z = rotate(inverse(q), j.array([0.0, 0.0, 1.0]))
    axis = j.stack((parent_z[:, 1], -parent_z[:, 0]), axis=1)
    sine = _norm(axis, axis=1)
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
    radius = _norm(strain[:, :2], axis=1, keepdims=True)
    local = threshold[:, :1] * (1 + c["bend_yield_spread"] * j.array([-1.0, 1.0]))
    beyond = j.maximum(radius - local, 0.0)
    # At a strictly inactive joint the increment is identically zero.
    # Use a positive base there to avoid 0**(n-1) for sublinear exponents.
    ratio = j.where(beyond > 0, beyond / local, 1.0)
    step = j.minimum(
        beyond, flow[:, :1] * local * ratio ** c["bend_flow_exponent"]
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
        soft_history, _norm(log(q)[:, :2], axis=1) * c["normalized_aspect"]
    )
    loss = -c["softening_max"] * j.expm1(-soft_history)
    lost = c["k"][:, :2] * loss[:, None]
    net = (moment - restoring).at[:, :2].add(lost * e0[:, :2])
    compliance = compliance.at[:, :2].divide(1 - compliance[:, :2] * lost)
    compression = j.maximum(direction[:, :, 2] @ forces, 0.0)
    bound = (c["breakaway_lever"] * compression)[:, None] * j.where(
        net[:, :2] * slip > 0, c["sliding_threshold_ratio"], 1.0
    )
    bend = net[:, :2] - j.clip(net[:, :2], -bound, bound)
    q = product(q, exp(compliance * net.at[:, :2].set(bend)))
    q /= _norm(q, axis=1, keepdims=True)
    if prescribed is not None:
        q = prescribed
    new_strain = log(product(inverse(ref), q))
    return (
        q,
        ref,
        new_strain,
        decay * z + gain * (new_strain - strain),
        soft_history,
        closure,
        stop_history,
        j.sign(bend),
    ), increment
