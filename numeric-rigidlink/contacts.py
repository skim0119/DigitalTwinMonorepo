"""Show only touching arm/environment pairs, excluding speculative Newton contacts."""

import numpy as np
from scipy.spatial.transform import Rotation


def touching(robot, assets):
    empty = np.empty((0, 3), dtype=np.float32)
    if not getattr(robot, "supports_contact", True):
        return empty, empty
    ids = [robot.scene_handles[a.name] for a in assets if a.contact]
    if not ids:
        return empty, empty
    # Refresh for the displayed state. The solver's buffer describes the previous substep.
    c = robot.contacts
    robot.collision_pipeline.collide(robot.state_0, c)
    count = int(c.rigid_contact_count.numpy()[0])
    if not count:
        return empty, empty
    s0 = c.rigid_contact_shape0.numpy()[:count]
    s1 = c.rigid_contact_shape1.numpy()[:count]
    bodies = robot.model.shape_body.numpy()
    first = np.isin(s0, ids) & np.isin(bodies[s1], robot.body_indices)
    second = np.isin(s1, ids) & np.isin(bodies[s0], robot.body_indices)
    indices = np.flatnonzero(first | second)
    if not len(indices):
        return empty, empty
    # Include both surface offsets before transforming the link point.
    # Newton stores the capsule's core and sphere's center separately from the radius.
    on_first = first[indices, None]
    p0 = c.rigid_contact_point0.numpy()[indices] + c.rigid_contact_offset0.numpy()[indices]
    p1 = c.rigid_contact_point1.numpy()[indices] + c.rigid_contact_offset1.numpy()[indices]
    surface = np.where(on_first, p0, p1)
    link = np.where(on_first, p1, p0)
    poses = robot.state_0.body_q.numpy()[bodies[np.where(first, s1, s0)[indices]]]
    world = Rotation.from_quat(poses[:, 3:]).apply(link) + poses[:, :3]
    normal = c.rigid_contact_normal.numpy()[indices] * np.where(on_first, 1.0, -1.0)
    mask = np.sum((world - surface) * normal, axis=1) <= 1.0e-6
    return surface[mask], normal[mask].astype(np.float32)
