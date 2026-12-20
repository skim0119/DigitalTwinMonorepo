import numpy as np
import trimesh
from contacts import touching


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
