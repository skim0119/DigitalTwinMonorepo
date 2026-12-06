"""Rotational standard linear solid with a moving plastic reference (PDF §2)."""

import math

import numpy as np


def product(p, q):
    """Hamilton product for arrays of xyzw quaternions."""
    pv, pw = p[..., :3], p[..., 3:]
    qv, qw = q[..., :3], q[..., 3:]
    vector = pw * qv + qw * pv + np.cross(pv, qv)
    return np.concatenate((vector, pw * qw - np.sum(pv * qv, axis=-1, keepdims=True)), axis=-1)


def inverse(q):
    return q * [-1, -1, -1, 1]


def rotate(q, v):
    vector = q[..., :3]
    cross = np.cross(vector, v)
    return v + 2 * (q[..., 3:] * cross + np.cross(vector, cross))


def rotation_exp(vector):
    angle = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.concatenate((0.5 * np.sinc(angle / (2 * np.pi)) * vector, np.cos(angle / 2)), axis=-1)


def rotation_log(q):
    q = np.where(q[..., 3:] < 0, -q, q)
    vector = q[..., :3]
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    scale = np.full_like(length, 2.0)
    np.divide(2 * np.arctan2(length, q[..., 3:]), length, out=scale, where=length > 1e-12)
    return scale * vector


class RotationalVEP:
    """One SO(3) reference and a relaxation spectrum per moving joint."""

    def __init__(self, stiffness, dt, *, branch_ratio, relaxation_time_s,
                 yield_angle_deg, plastic_rate_s_inv, damping_time_s,
                 breakaway_history_ratio=1., bend_yield_spread=0., transient_yield_fraction=0., bend_reference_recovery_s_inv=0., large_bend_stiffness_ratio=1., yield_xy_ratio=1., isotropic_yield_growth=0., radial_bend_yield=False, bend_time_scale=None, bend_memory_scale=None, surface_strain_per_rad=None, softening_max=0., softening_strain=0.15, cumulative_plastic_softening=False, maxwell_total_bend=False, sliding_threshold_ratio=1.,
                 hardening_ratio=0.0, plastic_exponent=1.0, fractional_order=1.0, second_branch_ratio=0.0, second_relaxation_time_s=10.0):
        alpha, tau, rate = branch_ratio, relaxation_time_s, plastic_rate_s_inv
        self.yield_angle = np.radians(yield_angle_deg)
        if (
            not np.isfinite([dt, alpha, tau, rate, damping_time_s]).all()
            or dt <= 0 or alpha < 0 or tau <= 0 or rate < 0 or damping_time_s <= 0
            or self.yield_angle.shape != (3,) or not np.isfinite(self.yield_angle).all()
            or np.any(self.yield_angle <= 0)
        ):
            raise ValueError("Use three positive yield angles, positive time constants, "
                             "and nonnegative branch ratio and plastic rate")
        if not np.isfinite(plastic_exponent) or plastic_exponent <= 0:
            raise ValueError("Plastic exponent must be positive and finite")
        if not np.isfinite(isotropic_yield_growth) or isotropic_yield_growth <= -1 or (isotropic_yield_growth and not radial_bend_yield):
            raise ValueError("Evolving yield requires radial bending flow and a positive limiting threshold")
        self.isotropic_yield_growth = isotropic_yield_growth
        if not np.isfinite(breakaway_history_ratio) or breakaway_history_ratio <= 0:
            raise ValueError("Breakaway history ratio must be positive")
        self.breakaway_history_ratio = breakaway_history_ratio
        if isotropic_yield_growth or breakaway_history_ratio != 1:
            self.accumulated_bend_flow = np.zeros((len(stiffness), 1))
        if not np.isfinite(yield_xy_ratio) or yield_xy_ratio <= 0 or (yield_xy_ratio != 1 and not radial_bend_yield):
            raise ValueError("Directional yield needs a positive ratio and radial bending flow")
        root = np.sqrt(yield_xy_ratio)
        self.yield_metric = None if yield_xy_ratio == 1 else np.array([1 / root, root])
        if not np.isfinite(large_bend_stiffness_ratio) or large_bend_stiffness_ratio <= 0:
            raise ValueError("Large-bend stiffness ratio must be positive and finite")
        if not np.isfinite(bend_reference_recovery_s_inv) or bend_reference_recovery_s_inv < 0:
            raise ValueError("Bending reference recovery rate must be nonnegative and finite")
        self.reference_retention = np.exp(-dt * bend_reference_recovery_s_inv)
        self.large_bend_stiffness_ratio = large_bend_stiffness_ratio
        self.bend_transition_rad = np.radians(10.)
        if not 0 <= bend_yield_spread < 1 or (bend_yield_spread and not radial_bend_yield):
            raise ValueError("Bending yield spread requires radial flow and a fraction in [0, 1)")
        self.bend_yield_spread = bend_yield_spread
        self.radial_bend_yield = radial_bend_yield
        self.plastic_exponent = plastic_exponent
        self.bend_flow_exponent = plastic_exponent
        if not np.isfinite(hardening_ratio) or hardening_ratio < 0:
            raise ValueError("Hardening ratio must be finite and nonnegative")
        self.hardening_ratio = hardening_ratio
        self.back_angle = np.zeros_like(stiffness) if hardening_ratio else None
        self.stiffness = stiffness
        if (not np.isfinite([fractional_order, second_branch_ratio, second_relaxation_time_s]).all()
                or not 0 < fractional_order <= 1 or second_branch_ratio < 0
                or second_relaxation_time_s <= 0 or (fractional_order < 1 and second_branch_ratio)):
            raise ValueError("Choose a fractional order in (0, 1] or an additional Maxwell branch")
        ratios, times = [alpha], [tau]
        if fractional_order < 1:
            # Midpoint quantiles of the positive Mittag-Leffler relaxation spectrum.
            p = (np.arange(32) + 0.5) / 32
            angle = np.pi * fractional_order
            times = tau * (np.sin(angle * p) / np.sin(angle * (1 - p))) ** (1 / fractional_order)
            ratios = np.full(32, alpha / 32)
        elif second_branch_ratio:
            ratios.append(second_branch_ratio)
            times.append(second_relaxation_time_s)
        self.ratios = np.asarray(ratios)
        scaled = dt / np.asarray(times)
        self.decay = np.exp(-scaled)[:, None, None]
        self.gain = (-np.expm1(-scaled) / scaled)[:, None, None]
        self.flow_scale = -math.expm1(-rate * dt)
        self.step_compliance = 1 / (stiffness * (damping_time_s / dt + 1 + np.dot(self.ratios, self.gain[:, 0, 0])))
        if bend_memory_scale is not None and np.ndim(bend_memory_scale) == 1:
            bend_memory_scale = bend_memory_scale[:, None]
        self.bend_memory_scale = bend_memory_scale
        if bend_memory_scale is not None:
            transient = np.dot(self.ratios, self.gain[:, 0, 0]) * bend_memory_scale
            self.step_compliance[:, :2] = 1 / (stiffness[:, :2] * (damping_time_s / dt + 1 + transient))
        if bend_time_scale is not None:
            local = np.broadcast_to(scaled[:, None, None], (len(times), *stiffness.shape)).copy()
            local[:, :, :2] /= bend_time_scale[None, :, None]
            self.decay = np.exp(-local)
            self.gain = -np.expm1(-local) / local
            transient = np.einsum("b,bja->ja", self.ratios, self.gain)
            if bend_memory_scale is not None:
                transient[:, :2] *= bend_memory_scale
            self.step_compliance = 1 / (stiffness * (damping_time_s / dt + 1 + transient))
        if not 0 <= softening_max < 1 or not np.isfinite(softening_strain) or softening_strain <= 0:
            raise ValueError("Softening requires a fraction in [0,1) and positive finite strain scale")
        if not 0 < sliding_threshold_ratio <= 1:
            raise ValueError("Sliding to static threshold ratio must be in (0, 1]")
        self.sliding_threshold_ratio = sliding_threshold_ratio
        self.sliding_direction = np.zeros_like(stiffness[:, :2]) if sliding_threshold_ratio < 1 else None
        self.maxwell_total_bend = maxwell_total_bend
        self.cumulative_plastic_softening = cumulative_plastic_softening
        self.softening_max = softening_max
        if softening_max:
            aspect = np.asarray(surface_strain_per_rad, dtype=float)
            if aspect.shape != (len(stiffness),) or not np.all(np.isfinite(aspect) & (aspect > 0)):
                raise ValueError("Softening needs a positive surface-strain factor per joint")
            self.normalized_aspect = aspect / softening_strain
            self.softening_history = np.zeros_like(aspect)
        self.reference = np.tile([0.0, 0.0, 0.0, 1.0], (len(stiffness), 1))
        self.strain = np.zeros_like(stiffness)
        if not np.isfinite(transient_yield_fraction) or not 0 <= transient_yield_fraction <= 1:
            raise ValueError("Transient bending yield fraction must be in [0,1]")
        self.transient_yield_fraction = transient_yield_fraction
        self.z = np.zeros((len(self.ratios), *stiffness.shape))

    def advance(self, rotation, moment, preload_stiffness=None, breakaway_moment=None):
        drive = self.strain if self.back_angle is None else self.strain - self.back_angle
        if self.transient_yield_fraction:
            # Previous-step Maxwell bending moment normalized by the nominal joint stiffness.
            transient_bend = np.einsum("b,bja->ja", self.ratios, self.z[:, :, :2])
            if self.bend_memory_scale is not None:
                transient_bend *= self.bend_memory_scale
            drive = drive.copy()
            drive[:, :2] += self.transient_yield_fraction * transient_bend
        excess = np.sign(drive) * np.maximum(np.abs(drive) - self.yield_angle, 0)
        increment = self.flow_scale * excess
        if self.plastic_exponent != 1:
            magnitude = self.yield_angle * (np.abs(excess) / self.yield_angle)**self.plastic_exponent
            increment = np.sign(excess) * np.minimum(np.abs(excess), self.flow_scale * magnitude)
        if self.radial_bend_yield:
            # Circular yield surface for isotropic bending; torsion keeps its own threshold.
            threshold = self.yield_angle[..., :1]
            if not np.array_equal(threshold, self.yield_angle[..., 1:2]):
                raise ValueError("Radial bending flow requires shared X/Y yield thresholds")
            if self.isotropic_yield_growth:
                saturation = -np.expm1(-self.accumulated_bend_flow / threshold)
                threshold = threshold * (1 + self.isotropic_yield_growth * saturation)
            metric_drive = drive[:, :2] if self.yield_metric is None else drive[:, :2] * self.yield_metric
            radius = np.linalg.norm(metric_drive, axis=1, keepdims=True)
            beyond = np.maximum(radius - threshold, 0)
            scale = np.broadcast_to(self.flow_scale, drive.shape)[:, :1]
            if self.bend_yield_spread:
                # Equal-volume weak and strong regions share the joint strain and plastic reference.
                local_thresholds = threshold * np.array([1 - self.bend_yield_spread, 1 + self.bend_yield_spread])
                local_excess = np.maximum(radius - local_thresholds, 0.)
                local_flow = scale * local_thresholds * (local_excess / local_thresholds)**self.bend_flow_exponent
                step = np.minimum(local_flow, local_excess / (1 + self.hardening_ratio)).mean(axis=1, keepdims=True)
            else:
                step = np.minimum(beyond, scale * threshold * (beyond / threshold)**self.bend_flow_exponent)
                step = np.minimum(step, beyond / (1 + self.hardening_ratio))
            increment[:, :2] = drive[:, :2] * (step / np.maximum(radius, 1e-15))
        if self.back_angle is not None:
            # A plastic increment changes both elastic strain and the yield center.
            limit = np.abs(excess) / (1 + self.hardening_ratio)
            if self.radial_bend_yield:
                limit[:, :2] = np.inf  # The bending increment was capped radially above.
            increment = np.clip(increment, -limit, limit)
            self.back_angle += self.hardening_ratio * increment
        if self.isotropic_yield_growth or self.breakaway_history_ratio != 1:
            self.accumulated_bend_flow += np.linalg.norm(increment[:, :2], axis=1, keepdims=True)
        if self.reference_retention < 1:
            residual = rotation_log(self.reference)
            residual[:, :2] *= self.reference_retention
            self.reference = rotation_exp(residual)
        self.reference = product(self.reference, rotation_exp(increment))
        e0 = rotation_log(product(inverse(self.reference), rotation))
        reference_step = e0 - self.strain
        if self.maxwell_total_bend:
            # Parallel bending branches see physical joint bend, including permanent set.
            old_bend = rotation_log(rotation)[:, :2]
            reference_step[:, :2] = 0.
        z0 = self.decay * self.z + self.gain * reference_step
        transient = np.einsum("b,bja->ja", self.ratios, z0)
        if self.bend_memory_scale is not None:
            transient[:, :2] *= self.bend_memory_scale
        restoring = self.stiffness * (e0 + transient)

        compliance = self.step_compliance
        if self.softening_max:
            if self.cumulative_plastic_softening:
                self.softening_history += np.linalg.norm(increment[:, :2], axis=1) * self.normalized_aspect
            else:
                bend = np.linalg.norm(rotation_log(rotation)[:, :2], axis=1)
                np.maximum(self.softening_history, bend * self.normalized_aspect, out=self.softening_history)
            loss = (-self.softening_max * np.expm1(-self.softening_history))[:, None]
            lost_stiffness = self.stiffness[:, :2] * loss
            restoring[:, :2] -= lost_stiffness * e0[:, :2]
            compliance = compliance.copy()
            compliance[:, :2] /= 1 - compliance[:, :2] * lost_stiffness

        if self.large_bend_stiffness_ratio != 1:
            # Smooth positive tangent from K near zero to ratio*K at large recoverable strain.
            e = e0[:, :2]
            u = e / self.bend_transition_rad
            k_eq = self.stiffness[:, :2] - lost_stiffness if self.softening_max else self.stiffness[:, :2]
            delta = k_eq * (self.large_bend_stiffness_ratio - 1)
            restoring[:, :2] += delta * (e - self.bend_transition_rad * np.arctan(u))
            compliance = compliance.copy()
            compliance[:, :2] /= 1 + compliance[:, :2] * delta * u**2 / (1 + u**2)

        if preload_stiffness is not None:
            restoring[:, :2] += preload_stiffness * e0[:, :2]
            compliance = compliance.copy()
            compliance[:, :2] /= 1 + compliance[:, :2] * preload_stiffness

        # Solve the damping and spring balance with a local diagonal tangent.
        # It is exact for a fixed-reference single-axis strain increment.
        net_moment = moment - restoring
        if breakaway_moment is not None:
            # Independent dry-friction sliders in the two local bending directions.
            bend = net_moment[:, :2]
            threshold = breakaway_moment
            if self.breakaway_history_ratio != 1:
                saturation = -np.expm1(-self.accumulated_bend_flow / self.yield_angle[..., :1])
                threshold = threshold * (1 + (self.breakaway_history_ratio - 1) * saturation)
            if self.sliding_direction is not None:
                # Continued slip sees kinetic friction. Rest or reversal requires breakaway again.
                threshold = threshold * np.where(bend * self.sliding_direction > 0, self.sliding_threshold_ratio, 1.)
            bend -= np.clip(bend, -threshold, threshold)
            if self.sliding_direction is not None:
                self.sliding_direction[:] = np.sign(bend)
        rotation = product(rotation, rotation_exp(compliance * net_moment))
        rotation /= np.linalg.norm(rotation, axis=1, keepdims=True)
        strain = rotation_log(product(inverse(self.reference), rotation))
        strain_step = strain - self.strain
        if self.maxwell_total_bend:
            strain_step[:, :2] = rotation_log(rotation)[:, :2] - old_bend
        self.z = self.decay * self.z + self.gain * strain_step
        self.strain = strain
        return rotation

