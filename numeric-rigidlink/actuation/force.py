"""Tendon guide geometry in the parent and child joint frames."""

import numpy as np


def guide_locations(arm, m):
    n = len(arm.tendon_angles)
    order = m.get("tendon_order", list(range(n)))
    if sorted(order) != list(range(n)):
        raise ValueError("Expected a permutation of tendon channels")
    angles = arm.tendon_angles[np.argsort(order)]
    radial = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(n)))
    fraction = m.get("moment_arm_fraction", 0.8)
    span = m.get("guide_span_fraction", 0.0)
    guides = np.zeros((2 * (arm.n - 1), n, 3))
    if not span:
        r = fraction * (arm.radii[:-1] + arm.radii[1:]) / 2
        guides[1::2] = r[:, None, None] * radial
    else:
        tip = m.get("tip_moment_fraction", fraction)
        x = np.cumsum(arm.segment_lengths) - arm.link_half_lengths
        x = (x - x[0]) / (x[-1] - x[0])
        curve = m.get("guide_curve_fraction", (tip + fraction) / 2)
        scale = (1 - x) ** 2 * fraction + 2 * x * (1 - x) * curve + x * x * tip
        points = (arm.radii * scale)[:, None, None] * radial
        guides[::2], guides[1::2] = points[:-1], points[1:]
        guides[::2, :, 2] = span * arm.link_half_lengths[:-1, None]
        guides[1::2, :, 2] = -span * arm.link_half_lengths[1:, None]
    return guides
