"""Newton Featherstone arm with the December VFP constitutive update."""

import math
import newton
import numpy as np
import warp as wp

from rotations import rotate
from scene import register_objects
from solvers.cylinder_contact import CylinderContact, correct, diagonal
from solvers.implicit import resolve_static_contact_points
from solvers.vfp import VFP, vector
from solvers.vfp_material import prepare, finish
from visualization.links import tapered_link_mesh


@wp.kernel
def ramp(load: wp.array(dtype=float), increment: wp.array(dtype=float)):
    i = wp.tid()
    load[i] += increment[i]


def along(z):
    return wp.transform(wp.vec3(0.0, 0.0, float(z)), wp.quat_identity())


class NewtonVFP(VFP):
    supports_contact = True

    def __init__(self, config, scene_objects=(), worlds=1):
        self.worlds = worlds
        self.load_fit(config)
        self.device = wp.get_device(config["solver"]["device"])
        self.dynamic = config["solver"]["name"] != "vfp"
        self.supports_contact = self.dynamic
        self.substeps = config["solver"].get("substeps", 4)
        with wp.ScopedDevice(self.device):
            self.build(tuple(scene_objects))
            if worlds == 1:
                self.reset()
            else:
                # Replay warms up before copying a planner snapshot into each arm.
                self.ref.assign(
                    np.tile(np.array([0, 0, 0, 1], np.float32), (19 * worlds, 1))
                )
                self.fk()

    def build(self, objects):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        b.inertia_absolute_tolerance = 1.0e-14
        joints, shapes = [], []
        for i, (h, r) in enumerate(zip(self.link_half_lengths, self.radii)):
            mass = float(self.model_data[20 + i] / 9.80665)
            side = float(mass * (r * r / 4 + h * h / 3))
            inertia = wp.mat33(
                side, 0.0, 0.0, 0.0, side, 0.0, 0.0, 0.0, float(mass * r * r / 2)
            )
            body = b.add_link(mass=mass, inertia=inertia, label=f"link_{i}")
            if objects and self.worlds == 1:
                shape = b.add_shape_convex_hull(
                    body,
                    mesh=tapered_link_mesh(r, h, sides=24),
                    cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu=0.4),
                )
                # The calibrated fold law represents adjacent ring compression.
                for other in shapes:
                    b.add_shape_collision_filter_pair(other, shape)
                shapes.append(shape)
            if i:
                joint = b.add_joint_ball(
                    i - 1,
                    body,
                    parent_xform=along(-self.link_half_lengths[i - 1]),
                    child_xform=along(h),
                    armature=0.0,
                    damping=0.0,
                    stiffness=0.0,
                )
            else:
                joint = b.add_joint_fixed(-1, body, child_xform=along(h))
            joints.append(joint)
        b.add_articulation(joints)
        self.scene_handles = register_objects(b, objects) if self.worlds == 1 else {}
        self.cylinder = None
        if len(objects) == 1 and getattr(objects[0].asset, "kind", None) == "Cylinder":
            self.cylinder = CylinderContact(objects[0].asset, self.radii, self.worlds)
        elif objects:
            self.substeps = max(32, self.substeps)
        if self.worlds != 1:
            if self.worlds < 1 or self.cylinder is None or not self.dynamic:
                raise ValueError(
                    "Batch replay requires a single cylinder and dynamic VFP"
                )
            # The analytic contact kernel uses one fixed cylinder per articulation.
            batch = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            batch.inertia_absolute_tolerance = b.inertia_absolute_tolerance
            batch.replicate(b, copy_count=self.worlds)
            b = batch
            objects = ()
        m = self.model = b.finalize()
        self.state_0, self.state_1 = m.state(), m.state()
        self.control = m.control()
        tiled = (
            self.device.is_cuda
            and self.device.arch >= 80
            and self.device.max_shared_memory_per_block >= 99 * 1024
        )
        self.solver = newton.solvers.SolverFeatherstone(
            m, angular_damping=0.0, update_mass_matrix_interval=1, use_tile_gemm=tiled
        )
        self.solver.joint_armature_effective = wp.clone(m.joint_armature)
        self.collision_pipeline = newton.CollisionPipeline(m) if objects else None
        self.contacts = self.collision_pipeline.contacts() if objects else None
        if objects:
            m.shape_material_ke.fill_(6000.0)
            m.shape_material_kd.fill_(0.2)
            m.shape_material_kf.fill_(40.0)
        self.coeffs = wp.array(np.r_[self.model_data, self.settings], dtype=float)
        self.extra = wp.zeros(13, dtype=float)
        self.held = wp.zeros((19 * self.worlds, 6), dtype=float)
        lengths = np.cumsum(self.segment_lengths[1:19])
        self.profile = wp.array(np.r_[0.0, lengths / lengths[-1]], dtype=float)
        self.ref = wp.empty(19 * self.worlds, dtype=wp.quat)
        self.history = wp.zeros((19 * self.worlds, 7), dtype=wp.vec3)
        self.load = wp.zeros(6 * self.worlds, dtype=float)
        self.increment = wp.zeros_like(self.load)
        self.graphs = {}

    def initialize(self, initial, forces):
        q = vector(initial, (19, 4))
        self.previous = vector(forces, (6,)).copy()
        self.ref.assign(q.astype(np.float32))
        self.history.zero_()
        self.held.zero_()
        if self.cylinder:
            self.cylinder.forces.zero_()
        self.state_0.joint_q.assign(q.ravel().astype(np.float32))
        self.state_0.joint_qd.zero_()
        self.fk()

    def fk(self):
        s = self.state_0
        newton.eval_fk(self.model, s.joint_q, s.joint_qd, s)

    def step(self, dt):
        s, out = self.state_0, self.state_1
        s.clear_forces()
        wp.launch(
            prepare,
            19 * self.worlds,
            inputs=[
                self.coeffs,
                s.joint_q,
                s.joint_qd,
                s.body_q,
                self.load,
                dt,
                self.ref,
                self.history,
                self.control.joint_f,
                self.solver.joint_armature_effective,
                self.extra,
                self.held,
                self.profile,
                self.dynamic,
            ],
            device=self.device,
        )
        if self.contacts is not None and not self.cylinder:
            c = self.contacts
            self.collision_pipeline.collide(s, c)
            wp.launch(
                resolve_static_contact_points,
                c.rigid_contact_max,
                inputs=[
                    c.rigid_contact_count,
                    self.model.shape_body,
                    c.rigid_contact_shape0,
                    c.rigid_contact_shape1,
                    c.rigid_contact_point0,
                    c.rigid_contact_point1,
                    c.rigid_contact_offset0,
                    c.rigid_contact_offset1,
                    c.rigid_contact_margin0,
                    c.rigid_contact_margin1,
                ],
                device=self.device,
            )
        if self.dynamic:
            self.solver.step(
                s, out, self.control, None if self.cylinder else self.contacts, dt
            )
        else:
            wp.copy(out.joint_qd, self.control.joint_f)
            if self.cylinder and self.cylinder.stiffness:
                self.solver.L.zero_()
                wp.launch(
                    diagonal,
                    57,
                    inputs=[self.solver.joint_armature_effective, self.solver.L],
                )
        if self.cylinder and self.cylinder.stiffness:
            self.cylinder.solve(s, out, self.coeffs, self.solver.L, dt, self.dynamic)
        elif not self.dynamic:
            wp.launch(
                correct, 19, inputs=[s.joint_q, out.joint_qd, dt, out.joint_q, False]
            )
        self.state_0, self.state_1 = out, s
        self.fk()
        wp.launch(
            finish,
            19 * self.worlds,
            inputs=[self.coeffs, out.joint_q, dt, self.ref, self.history],
            device=self.device,
        )

    def pair(self, dt):
        # Two swaps restore the original state buffers for graph replay.
        for _ in range(2):
            wp.launch(ramp, 6, inputs=[self.load, self.increment], device=self.device)
            self.step(dt)

    def integrate(self, forces, delta):
        forces = vector(forces, (6,))
        if not 0 <= delta <= 60:
            raise ValueError("Invalid VFP frame interval")
        count = math.ceil(
            delta * (60 * self.substeps) - (1.0e-10 if self.dynamic else 0.0)
        )
        with wp.ScopedDevice(self.device):
            if (
                self.device.is_cuda
                and count == self.substeps
                and count % 2 == 0
                and math.isclose(delta, self.frame_dt)
            ):
                self.load.assign(self.previous.astype(np.float32))
                self.increment.assign(
                    ((forces - self.previous) / count).astype(np.float32)
                )
                key = id(self.state_0)
                if key not in self.graphs:
                    # Warm lazy solver allocations before recording launches.
                    self.pair(self.frame_dt / count)
                    with wp.ScopedCapture(device=self.device) as capture:
                        self.pair(self.frame_dt / count)
                    self.graphs[key] = capture.graph
                    count -= 2
                for _ in range(count // 2):
                    wp.capture_launch(self.graphs[key])
            else:
                for i in range(count):
                    self.load.assign(
                        (
                            self.previous + (forces - self.previous) * ((i + 1) / count)
                        ).astype(np.float32)
                    )
                    self.step(delta / count)
            poses = self.state_0.body_q.numpy()[: self.n]
            self.ends[:, 3:] = poses[:, 3:]
            self.ends[:, 3:] /= np.linalg.norm(self.ends[:, 3:], axis=1, keepdims=True)
            self.ends[:, :3] = np.cumsum(
                rotate(self.ends[:, 3:], 2 * self.offset), axis=0
            )
        self.previous = forces.copy()
        if not np.isfinite(self.ends).all():
            raise RuntimeError("Non-finite Newton VFP pose")
