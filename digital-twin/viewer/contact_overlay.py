"""Show only touching arm/environment pairs, excluding speculative Newton contacts."""
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def touching(robot, assets):
    empty = np.empty((0, 3), dtype=np.float32)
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
    # Static shapes use world points. Arm points are in link coordinates.
    on_first = first[indices, None]
    p0 = c.rigid_contact_point0.numpy()[indices]
    p1 = c.rigid_contact_point1.numpy()[indices]
    surface = np.where(on_first, p0, p1)
    link = np.where(on_first, p1, p0)
    poses = robot.state_0.body_q.numpy()[bodies[np.where(first, s1, s0)[indices]]]
    world = Rotation.from_quat(poses[:, 3:]).apply(link) + poses[:, :3]
    normal = c.rigid_contact_normal.numpy()[indices] * np.where(on_first, 1., -1.)
    margins = c.rigid_contact_margin0.numpy()[indices] + c.rigid_contact_margin1.numpy()[indices]
    mask = np.sum((world - surface) * normal, axis=1) <= margins + 1.e-6
    return surface[mask], normal[mask].astype(np.float32)


class ContactOverlay:
    def __init__(self, gui, scene):
        self.scene = scene
        with gui.add_folder("Contact visualization", expand_by_default=False):
            self.points = gui.add_checkbox("Contact points", False)
            self.normals = gui.add_checkbox("Contact normals", False)
            self.geometry = gui.add_checkbox("Collision geometry", False)
            gui.add_markdown("Normals point from the object toward the arm. Length is fixed.")
        self.arm = []
        self.dots = self.lines = None

    def render(self, robot, assets):
        if self.geometry.value:
            if not self.arm:
                for i, (r, h) in enumerate(zip(robot.radii, robot.link_half_lengths)):
                    mesh = trimesh.creation.cylinder(radius=r, height=h * 2, sections=16)
                    self.arm.append(self.scene.add_mesh_simple(
                        f"/collision/arm/{i}", mesh.vertices, mesh.faces,
                        color=(59, 238, 162), wireframe=True))
            poses = robot.state_0.body_q.numpy()[robot.body_indices]
            for node, pose in zip(self.arm, poses):
                node.position = pose[:3]
                node.wxyz = pose[[6, 3, 4, 5]]
        for node in self.arm:
            node.visible = self.geometry.value

        points = []
        if self.points.value or self.normals.value:
            points, normals = touching(robot, assets)
        if len(points) and self.points.value:
            if self.dots is None:
                self.dots = self.scene.add_point_cloud(
                    "/collision/points", points, (255, 42, 85), point_size=.005, point_shape="circle")
            else:
                self.dots.points = points
        if len(points) and self.normals.value:
            lines = np.stack([points, points + .02 * normals], axis=1)
            if self.lines is None:
                self.lines = self.scene.add_line_segments(
                    "/collision/normals", lines, (245, 75, 100), thickness=.0015)
            else:
                self.lines.points = lines
        if self.dots is not None:
            self.dots.visible = bool(len(points) and self.points.value)
        if self.lines is not None:
            self.lines.visible = bool(len(points) and self.normals.value)
