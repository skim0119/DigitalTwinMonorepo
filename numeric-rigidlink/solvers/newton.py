"""Force-controlled 3D rigid-link SpiRob using Newton.

This is a reduced-order tendon-actuated rod, not a calibrated soft continuum model.
Evenly spaced ideal tendons generate generalized joint torques through local moment arms.
"""

from __future__ import annotations

import math
from pathlib import Path

import newton
import numpy as np
import warp as wp

from scene import register_objects
from spirob.geometry import DEFAULT_GEOMETRY, read_link_geometry
from spirob.materials.elastic import section_properties
from spirob.materials.warp_joint import JointLaw


@wp.kernel
def anneal_body_velocities(velocity: wp.array(dtype=wp.spatial_vector), factor: float):
    i = wp.tid()
    velocity[i] = velocity[i] * factor


@wp.kernel
def anneal_joint_velocities(velocity: wp.array(dtype=float), factor: float):
    i = wp.tid()
    velocity[i] = velocity[i] * factor


class SpiRob:
    measured_link_layout = False

    def __init__(
        self,
        *,
        links=20,
        stiffness=1e6,
        density=172.5,
        poisson_ratio=0.5,
        geometry_file=None,
        twist_stiffness=None,
        joint_limit_deg=30.0,
        substeps=64,
        num_tendon=6,
        ramp_time=0.5,
        velocity_annealing_rate_s_inv=10.0,
        joint_damping=0.15,
        integration="implicit",
        use_tile_gemm=False,
        worlds=1,
        config=None,
        scene_objects=(),
        joint_loads=None,
        apply_body_loads=None,
    ):
        if integration != ("xpbd" if self.measured_link_layout else "implicit"):
            raise ValueError("Use implicit force control or routed XPBD")
        self.worlds = worlds
        if worlds < 1 or (
            worlds > 1 and (scene_objects or apply_body_loads or joint_loads)
        ):
            raise ValueError("Batched models require the built-in force actuator")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        self.integration = integration
        self.use_tile_gemm = use_tile_gemm
        if (
            not math.isfinite(velocity_annealing_rate_s_inv)
            or velocity_annealing_rate_s_inv < 0
            or not math.isfinite(joint_damping)
            or joint_damping < 0
        ):
            raise ValueError("Damping settings must be finite and nonnegative")
        self.velocity_annealing_rate_s_inv = float(velocity_annealing_rate_s_inv)
        self.joint_damping = float(joint_damping)
        if num_tendon < 1:
            raise ValueError("num_tendon must be positive")
        if not math.isfinite(ramp_time) or ramp_time < 0:
            raise ValueError("ramp_time must be finite and nonnegative")
        if not math.isfinite(joint_limit_deg) or not 0 < joint_limit_deg < 90:
            raise ValueError("joint_limit_deg must be between 0 and 90 degrees")
        if not 0 < poisson_ratio < 0.5 + 1e-12:
            raise ValueError("poisson_ratio must be in (0, 0.5]")
        self.poisson_ratio = poisson_ratio
        self.geometry_file = Path(geometry_file) if geometry_file else DEFAULT_GEOMETRY
        self.segment_lengths, inner, outer = read_link_geometry(
            self.geometry_file, links
        )
        self.inner_radii, self.radii = inner, outer
        self.length = float(np.sum(self.segment_lengths))
        self.segment_length = float(np.mean(self.segment_lengths))
        self.second_moment, self.bending_compliance = section_properties(
            self.segment_lengths, inner, outer
        )
        self.polar_moment = 2 * self.second_moment
        self.youngs_modulus = np.asarray(stiffness, dtype=float)
        if self.youngs_modulus.ndim == 0:
            self.youngs_modulus = np.full(links - 1, float(self.youngs_modulus))
        if (
            self.youngs_modulus.shape != (links - 1,)
            or not np.isfinite(self.youngs_modulus).all()
            or np.any(self.youngs_modulus <= 0)
        ):
            raise ValueError(
                "stiffness must be positive Young's modulus scalar or one value per joint"
            )
        self.torsion_compliance = (
            self.segment_lengths[:-1] / self.polar_moment[:-1]
            + self.segment_lengths[1:] / self.polar_moment[1:]
        )
        self.stiffness = 2 * self.youngs_modulus / self.bending_compliance
        shear_modulus = self.youngs_modulus / (2 * (1 + poisson_ratio))
        twist_stiffness = (
            2 * shear_modulus / self.torsion_compliance
            if twist_stiffness is None
            else twist_stiffness
        )
        twist_stiffness = np.asarray(twist_stiffness, dtype=float)
        if (
            self.stiffness.shape != (links - 1,)
            or not np.isfinite(self.stiffness).all()
            or np.any(self.stiffness <= 0)
        ):
            raise ValueError("stiffness must be positive scalar or one value per joint")
        if twist_stiffness.ndim == 0:
            twist_stiffness = np.full(links - 1, float(twist_stiffness))
        if (
            twist_stiffness.shape != (links - 1,)
            or not np.isfinite(twist_stiffness).all()
            or np.any(twist_stiffness < 0)
        ):
            raise ValueError(
                "twist_stiffness must be finite, nonnegative, and scalar or per-joint"
            )
        self.twist_stiffness = twist_stiffness
        self.n = links
        self.tendon_angles = 2.0 * np.pi * np.arange(num_tendon) / num_tendon
        self.ramp_time = ramp_time
        self.applied_tensions = np.zeros(
            num_tendon if worlds == 1 else (worlds, num_tendon)
        )
        self.ramp_start = self.applied_tensions.copy()
        self.ramp_target = self.applied_tensions.copy()
        self.ramp_elapsed = np.zeros_like(self.applied_tensions)
        self.joint_limit = math.radians(joint_limit_deg)
        self.sim_time = 0.0
        self.fps = 60.0
        self.frame_dt = 1.0 / self.fps
        self.substeps = substeps
        self.dt = self.frame_dt / substeps

        # Model coordinates in meters, +Z upward. The arm hangs from the origin.
        base_z = 0.0
        self.gravity_z = 0.0 if self.measured_link_layout else -9.81
        builder = newton.ModelBuilder(
            up_axis=newton.Axis.Z, gravity=(0.0, 0.0, self.gravity_z)
        )
        if self.measured_link_layout:
            # Keep fixture and link indices in the order of the measured XPBD model.
            self.scene_handles = register_objects(builder, scene_objects)
        # The floor grid is visual only; the robot has a fixed base.
        joints = []
        bodies = []
        self.link_half_lengths = self.segment_lengths / 2
        for i in range(links):
            h = self.link_half_lengths[i]
            z = -np.sum(self.segment_lengths[:i]) - h
            r = float(self.radii[i])
            b = builder.add_link(
                xform=wp.transform(p=wp.vec3(0.0, 0.0, z), q=wp.quat_identity()),
                label=f"segment_{i:02d}",
            )
            mass = (
                density
                * math.pi
                * (r**2 - self.inner_radii[i] ** 2)
                * self.segment_lengths[i]
            )
            builder.add_shape_cylinder(
                b,
                radius=r,
                half_height=h,
                cfg=newton.ModelBuilder.ShapeConfig(
                    density=density, is_visible=not self.measured_link_layout
                ),
            )
            if self.measured_link_layout:
                from visualization.links import LINK_COLOR, tapered_link_mesh

                mesh = tapered_link_mesh(
                    r, h, tip_shape=self.tip_shape if i == links - 1 else None
                )
                builder.add_shape_mesh(
                    b,
                    mesh=mesh,
                    color=LINK_COLOR,
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0,
                        has_shape_collision=False,
                        has_particle_collision=False,
                    ),
                )
            builder.body_mass[b] = mass
            # Hollow cylinder about its COM. Replacing only the solid mass would
            # give the wrong angular inertia for the measured wall thickness.
            radial_sq = r * r + self.inner_radii[i] ** 2
            side = mass * (3 * radial_sq + 4 * h * h) / 12
            builder.body_inertia[b] = wp.mat33(
                float(side),
                0.0,
                0.0,
                0.0,
                float(side),
                0.0,
                0.0,
                0.0,
                float(mass * radial_sq / 2),
            )
            bodies.append(b)
            if i == 0:
                joints.append(
                    builder.add_joint_fixed(
                        parent=-1,
                        child=b,
                        parent_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, base_z), q=wp.quat_identity()
                        ),
                        child_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, h), q=wp.quat_identity()
                        ),
                        label="fixed_base",
                    )
                )
            else:
                Dof = newton.ModelBuilder.JointDofConfig
                # Apply a gradual drive near the nominal limit; retain a wider
                # outer limit as a backup. XPBD projects it; articulated
                # dynamics use Newton's native penalty coefficients.
                bound = 2.0 * self.joint_limit
                axes = [
                    Dof(
                        axis=newton.Axis.X,
                        limit_lower=-bound,
                        limit_upper=bound,
                        target_ke=float(self.stiffness[i - 1]),
                        target_kd=self.joint_damping,
                        rest_q=0.0,
                    ),
                    Dof(
                        axis=newton.Axis.Y,
                        limit_lower=-bound,
                        limit_upper=bound,
                        target_ke=float(self.stiffness[i - 1]),
                        target_kd=self.joint_damping,
                        rest_q=0.0,
                    ),
                    Dof(
                        axis=newton.Axis.Z,
                        limit_lower=-bound,
                        limit_upper=bound,
                        target_ke=float(self.twist_stiffness[i - 1]),
                        target_kd=self.joint_damping,
                        rest_q=0.0,
                    ),
                ]
                joints.append(
                    builder.add_joint_d6(
                        parent=bodies[i - 1],
                        child=b,
                        linear_axes=[],
                        angular_axes=axes,
                        parent_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, -self.link_half_lengths[i - 1]),
                            q=wp.quat_identity(),
                        ),
                        child_xform=wp.transform(
                            p=wp.vec3(0.0, 0.0, h), q=wp.quat_identity()
                        ),
                        label=f"bend_{i:02d}",
                        collision_filter_parent=True,
                    )
                )
        builder.add_articulation(joints, label="SpiRob")
        self.body_indices = np.asarray(bodies, dtype=np.int64)
        builder.color()

        if not self.measured_link_layout:
            self.scene_handles = register_objects(builder, scene_objects)
        self.joint_loads = joint_loads
        self.apply_body_loads = apply_body_loads
        if worlds > 1:
            batch = newton.ModelBuilder(gravity=(0.0, 0.0, self.gravity_z))
            batch.replicate(builder, copy_count=worlds)
            builder = batch
            self.body_indices = np.arange(worlds * links)
            joints = list(range(worlds * links))
        # The terminal ring is only 0.4 mm high. Newton's general-purpose
        # absolute inertia floor exceeds its physical transverse moment.
        builder.inertia_absolute_tolerance = 1.0e-14
        self.model = builder.finalize()
        self.solver = self._make_solver()
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.collision_pipeline = (
            newton.CollisionPipeline(self.model)
            if scene_objects or self.measured_link_layout
            else None
        )
        self.contacts = (
            self.collision_pipeline.contacts() if self.collision_pipeline else None
        )
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        # Resolve DOF indices dynamically from the joint layout.
        moving = np.asarray(joints).reshape(worlds, links)[:, 1:].ravel()
        qd_starts = self.model.joint_qd_start.numpy()
        self.dof_indices = np.array(
            [int(qd_starts[j]) + axis for j in moving for axis in (0, 1)],
            dtype=np.int64,
        )
        q_starts = self.model.joint_q_start.numpy()
        self.q_indices = np.array(
            [int(q_starts[j]) + axis for j in moving for axis in (0, 1)],
            dtype=np.int64,
        )
        target_starts = self.model.joint_target_q_start.numpy()
        self.target_indices = np.array(
            [int(target_starts[j]) + axis for j in moving for axis in (0, 1)],
            dtype=np.int64,
        )
        self.plot_q = wp.clone(self.model.joint_q)
        self.plot_qd = wp.clone(self.model.joint_qd)
        self._original_q = self.model.joint_q.numpy().copy()
        self._original_qd = self.model.joint_qd.numpy().copy()

        self.config = config or dict(
            elasticity=dict(youngs_modulus_pa=stiffness, poisson_ratio=poisson_ratio),
            mechanics={}
            if twist_stiffness is None
            else dict(twist_stiffness=twist_stiffness),
            viscoelasticity={},
            plasticity={},
            solver=dict(joint_damping=joint_damping),
        )
        self.material = JointLaw(self, [self.config] * worlds)

    def _make_solver(self):
        if self.integration == "implicit":
            from solvers.implicit import SolverImplicitDrive

            return SolverImplicitDrive(self.model, use_tile_gemm=self.use_tile_gemm)
        return newton.solvers.SolverXPBD(self.model, iterations=24)

    def link_endpoints(self, poses):
        """Distal cylinder ends for link poses in model order."""
        from rotations import rotate

        local = np.zeros((self.n, 3))
        local[:, 2] = -self.link_half_lengths
        return poses[:, :3] + rotate(poses[:, 3:], local)

    def solver_settings(self):
        settings = {"integration": self.integration}
        if self.integration == "implicit":
            settings["method"] = "implicit-featherstone"
            settings["outer_joint_stop_method"] = "penalty"
        else:
            settings.update(
                method="XPBD", iterations=24, outer_joint_stop_method="projection"
            )
        return settings

    def reset(self):
        self.state_0.joint_q.assign(self._original_q)
        self.state_0.joint_qd.assign(self._original_qd)
        newton.eval_fk(
            self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0
        )
        self.material.reset()
        self.control.joint_target_q.zero_()
        self.control.joint_f.zero_()
        self.sim_time = 0.0
        self.applied_tensions.fill(0.0)
        self.ramp_start.fill(0.0)
        self.ramp_target.fill(0.0)
        self.ramp_elapsed.fill(0.0)

    def set_tendon_efforts(self):
        if self.joint_loads is None:
            self.material.forces.assign(
                np.asarray(self.applied_tensions, dtype=np.float32).reshape(
                    self.worlds, -1
                )
            )
        else:
            self.material.external.assign(self.joint_loads(self))

    def update_soft_limits(self):
        self.material.apply(self.state_0.joint_q)

    def advance_frame(self, targets=None):
        if targets is not None:
            changed = targets != self.ramp_target
            self.ramp_start[changed] = self.applied_tensions[changed]
            self.ramp_target[changed] = targets[changed]
            self.ramp_elapsed[changed] = 0.0
            self.ramp_elapsed += self.frame_dt
            fraction = (
                np.minimum(self.ramp_elapsed / self.ramp_time, 1.0)
                if self.ramp_time
                else 1.0
            )
            self.applied_tensions = self.ramp_start + fraction * (
                self.ramp_target - self.ramp_start
            )
        self.set_tendon_efforts()
        self.step_frame()
        self.sim_time += self.frame_dt

    def step_frame(self):
        # The same factor acts on linear and angular body velocities.
        annealing_factor = math.exp(-self.velocity_annealing_rate_s_inv * self.dt)
        for _ in range(self.substeps):
            self.substep(annealing_factor)

    def substep(self, annealing_factor):
        self.update_soft_limits()
        self.state_0.clear_forces()
        if self.apply_body_loads is not None:
            self.apply_body_loads(self, self.state_0, self.dt)
        if self.collision_pipeline:
            self.collision_pipeline.collide(self.state_0, self.contacts)
        self.solver.step(
            self.state_0, self.state_1, self.control, self.contacts, self.dt
        )
        if self.integration == "implicit":
            # Articulated dynamics evolve joint velocities. Rebuild body
            # velocities from them so damping also respects connectivity.
            wp.launch(
                anneal_joint_velocities,
                dim=self.model.joint_dof_count,
                inputs=[self.state_1.joint_qd, annealing_factor],
                device=self.model.device,
            )
            newton.eval_fk(
                self.model,
                self.state_1.joint_q,
                self.state_1.joint_qd,
                self.state_1,
            )
        else:
            wp.launch(
                anneal_body_velocities,
                dim=self.model.body_count,
                inputs=[self.state_1.body_qd, annealing_factor],
                device=self.model.device,
            )
        self.state_0, self.state_1 = self.state_1, self.state_0
