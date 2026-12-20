"""Procedural visuals from axial sections of the printed CAD links."""

import newton
import numpy as np

LINK_COLOR = (0.66, 0.68, 0.70)


def tapered_link_mesh(radius, half_length, *, tip_shape=None, sides=64):
    """Revolve a common asymmetric CAD cross-section scaled by the outer radius."""
    # Ordered from the lower shoulder up the outer wall, then back down the bore.
    # Visual height follows the printed taper, including at the terminal link
    # where the last measured joint spacing is much shorter than the part.
    if tip_shape in (None, "procedural"):
        distal = [(-0.58, 0.21), (-0.45, 1.0)]
    elif tip_shape == "flat":
        distal = [(-0.58, 1.0)]
    elif tip_shape == "round":
        # Ellipsoidal cap, from the bore lip to the cylindrical outer wall.
        theta = np.linspace(np.arcsin(0.11), np.pi / 2, 17)
        z = -0.12 - 0.46 * np.cos(theta) / np.cos(theta[0])
        distal = list(zip(z, np.sin(theta)))
    else:
        raise ValueError(f"Unknown tip shape: {tip_shape}")
    section = distal + [(0.17, 1.0), (0.46, 0.22), (0.58, 0.22), (0.58, 0.11)]
    if tip_shape != "round":
        section.append((-0.58, 0.11))
    heights, radii = radius * np.asarray(section).T
    # Follow the arm envelope (~0.93 mm radius loss per 20.05 mm pitch).
    # Keep the maximum diameter at the proximal edge of the outer wall.
    wall = radii > 0.22 * radius
    radii[wall] *= 1.0 - 0.046 * np.maximum(0.17 - heights[wall] / radius, 0.0)

    # Anchor the neck at the proximal joint. The terminal 0.4 mm interval
    # locates the simulated endpoint, not the center of the printed cap.
    heights -= max(0.0, 0.58 * radius - float(half_length))
    angles = np.arange(sides) * (2 * np.pi / sides)
    x = radii[:, None] * np.cos(angles)
    y = radii[:, None] * np.sin(angles)
    vertices = np.stack((x, y, np.broadcast_to(heights[:, None], x.shape)), axis=-1)
    # The return path down the bore and the wrap to the first ring close both ends.
    a = np.arange(x.size).reshape(x.shape)
    b = np.roll(a, -1, axis=1)
    c = np.roll(a, -1, axis=0)
    d = np.roll(c, -1, axis=1)
    triangles = np.stack((a, b, d, a, d, c), axis=-1)
    return newton.Mesh(vertices.reshape(-1, 3).astype(np.float32),
                       triangles.ravel().astype(np.int32), compute_inertia=False)
