"""Device-resident D6 material history, one Warp thread per moving joint."""

import numpy as np
import warp as wp


@wp.struct
class Joint:
    threshold: wp.vec3
    flow: float
    exponent: float
    spread: float
    radial: int
    soften: float
    aspect: float
    fold: float
    fold_gain: float
    transient: float
    friction: float
    sliding: float
    contact: float
    preload: float
    contact_gain: float
    lower: float
    upper: float
    fractional: float


@wp.struct
class History:
    reference: wp.vec3
    strain: wp.vec3
    memory: wp.vec3
    accumulated: float
    peak: float
    closure: float
    stop: float
    slip: wp.vec2
    resistance: wp.vec2


@wp.func
def flow(x: float, threshold: float, rate: float, exponent: float):
    beyond = wp.max(wp.abs(x) - threshold, 0.0)
    return wp.sign(x) * wp.min(
        beyond, rate * threshold * wp.pow(beyond / threshold, exponent)
    )


@wp.func
def smooth(x: float):
    t = wp.clamp(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@wp.kernel
def update(
    count: int,
    dt: float,
    limit: float,
    prescribed: int,
    params: wp.array(dtype=Joint),
    history: wp.array(dtype=History),
    coords: wp.array2d(dtype=int),
    q: wp.array(dtype=float),
    poses: wp.array(dtype=wp.transform),
    forces: wp.array2d(dtype=float),
    guides: wp.array2d(dtype=wp.vec3),
    gains: wp.array2d(dtype=wp.vec2),
    stiffness: wp.array(dtype=float),
    damping: wp.array(dtype=float),
    branch_params: wp.array2d(dtype=wp.vec2),
    branches: wp.array2d(dtype=wp.vec3),
    weights: wp.array2d(dtype=float),
    samples: wp.array2d(dtype=wp.vec3),
    cursor: wp.array(dtype=int),
    external: wp.array(dtype=float),
    targets: wp.array(dtype=float),
    effort: wp.array(dtype=float),
):
    i = wp.tid()
    w = i // count
    j = i % count
    p = params[i]
    h = history[i]
    qi = coords[i, 0]
    di = coords[i, 1]
    ti = coords[i, 2]
    angle = wp.vec3(q[qi], q[qi + 1], q[qi + 2])
    strain = angle - h.reference
    inc = wp.vec3()
    for axis in range(3):
        inc[axis] = flow(strain[axis], p.threshold[axis], p.flow, p.exponent)
    if p.radial != 0:
        bend = wp.length(wp.vec2(strain[0], strain[1]))
        step = 0.5 * (
            flow(bend, p.threshold[0] * (1.0 - p.spread), p.flow, p.exponent)
            + flow(bend, p.threshold[0] * (1.0 + p.spread), p.flow, p.exponent)
        )
        for axis in range(2):
            inc[axis] = strain[axis] * step / wp.max(bend, 1.0e-12)
    h.accumulated += wp.length(inc)
    h.reference += inc
    strain -= inc
    memory = wp.vec3()
    for b in range(branches.shape[0]):
        coeff = branch_params[b, i]
        z = coeff[0] * branches[b, i] + coeff[1] * (strain - h.strain)
        branches[b, i] = z
        memory += z
    if samples.shape[0] > 0:
        head = cursor[0] % samples.shape[0]
        samples[head, i] = strain
        for lag in range(wp.min(cursor[0] + 1, samples.shape[0])):
            memory += (
                p.fractional
                * weights[w, lag]
                * samples[(head + samples.shape[0] - lag) % samples.shape[0], i]
            )
    h.memory = memory
    h.strain = strain
    torque = wp.vec3()
    compression = float(0.0)
    mix = float(1.0)
    if prescribed != 0:
        peak = float(0.0)
        for t in range(forces.shape[1]):
            peak = wp.max(peak, forces[w, t])
        if p.contact > 0.0:
            mix = smooth((peak - p.lower) / (p.upper - p.lower))
        body = coords[i, 3]
        relative = wp.quat_inverse(
            wp.transform_get_rotation(poses[body + 1])
        ) * wp.transform_get_rotation(poses[body])
        for t in range(forces.shape[1]):
            g = gains[w, t]
            tension = forces[w, t] * ((1.0 - mix) * g[0] + mix * g[1])
            child = guides[2 * j + 1, t]
            direction = wp.vec3(0.0, 0.0, 1.0)
            if child[2] < 0.0:
                direction = wp.normalize(
                    wp.quat_rotate(relative, guides[2 * j, t]) - child
                )
            torque += tension * wp.cross(child, direction)
            compression += tension * direction[2]
    else:
        torque = wp.vec3(external[di], external[di + 1], external[di + 2])
    compression = wp.max(compression, 0.0)
    magnitude = wp.length(wp.vec2(angle[0], angle[1]))
    h.peak = wp.max(h.peak, magnitude * p.aspect)
    loss = p.soften * (1.0 - wp.exp(-h.peak))
    closure = wp.max(magnitude - p.fold, 0.0)
    if closure > 0.0 and branches.shape[0] > 0:
        d = branch_params[0, i][0]
        h.stop = d * h.stop + (closure - h.closure)
    else:
        h.stop = 0.0
    h.closure = closure
    stop = (
        p.fold_gain
        * wp.max(0.0, closure + p.transient * h.stop)
        / wp.max(magnitude, 1.0e-12)
    )
    trial = wp.vec2()
    slip = wp.vec2()
    for axis in range(3):
        k = stiffness[di + axis]
        target = h.reference[axis]
        m = torque[axis] - memory[axis]
        if axis < 2:
            if p.fold_gain > 0.0:
                m -= k * stop * angle[axis]
            else:
                target -= (
                    wp.sign(angle[axis])
                    * 0.2
                    * limit
                    * smooth((wp.abs(angle[axis]) - 0.65 * limit) / (0.35 * limit))
                )
            m += k * loss * strain[axis]
            net = m - k * (angle[axis] - target)
            bound = p.friction * compression
            if net * h.slip[axis] > 0.0:
                bound *= p.sliding
            slip[axis] = wp.clamp(net, -bound, bound)
            h.slip[axis] = wp.sign(net - slip[axis])
            a = p.contact * k / (k + damping[di + axis] / dt)
            trial[axis] = (h.resistance[axis] + a * net) / (1.0 + a)
        targets[ti + axis] = target
        effort[di + axis] = m
    cap = p.contact_gain * wp.sqrt(compression * compression + p.preload * p.preload)
    trial *= wp.min(1.0, cap / wp.max(1.0e-15, wp.length(trial)))
    h.resistance = (1.0 - mix) * trial + mix * slip
    for axis in range(2):
        effort[di + axis] -= h.resistance[axis]
    history[i] = h


@wp.kernel
def increment(cursor: wp.array(dtype=int)):
    cursor[0] += 1


class JointLaw:
    """Fixed buffers across generations. Parameter uploads never change graph pointers."""

    def __init__(self, arm, configs):
        self.arm = arm
        self.count = n = arm.n - 1
        self.worlds = W = len(configs)
        vis = configs[0]["viscoelasticity"]
        model = vis.get("model", "linear")
        B = len(vis["branch_stiffness"]) if model == "maxwell" else 0
        H = (
            int(np.ceil(vis["history_seconds"] / arm.dt)) + 1
            if model == "fractional"
            else 0
        )
        N = n * W
        self.params = wp.zeros(N, dtype=Joint)
        self.history = wp.zeros(N, dtype=History)
        self.branch_params = wp.zeros((B, N), dtype=wp.vec2)
        self.branches = wp.zeros((B, N), dtype=wp.vec3)
        self.weights = wp.zeros((W, H), dtype=float)
        self.samples = wp.zeros((H, N), dtype=wp.vec3)
        self.cursor = wp.zeros(1, dtype=int)
        self.forces = wp.zeros((W, len(arm.tendon_angles)), dtype=float)
        self.gains = wp.zeros(self.forces.shape, dtype=wp.vec2)
        self.external = wp.zeros_like(arm.control.joint_f)
        self.coords = wp.array(
            np.column_stack(
                [
                    arm.q_indices[::2],
                    arm.dof_indices[::2],
                    arm.target_indices[::2],
                    arm.body_indices.reshape(W, -1)[:, :-1].ravel(),
                ]
            ),
            dtype=int,
        )
        from actuation.force import guide_locations

        self.guides = wp.array(
            guide_locations(arm, configs[0]["mechanics"]), dtype=wp.vec3
        )
        self.configure(configs)

    def reset(self):
        self.history.zero_()
        self.branches.zero_()
        self.cursor.zero_()
        self.samples.zero_()
        self.external.zero_()
        self.forces.zero_()

    def configure(self, configs):
        arm = self.arm
        N = self.count
        W = self.worlds
        if len(configs) != W:
            raise ValueError("One configuration required per world")
        x = np.cumsum(arm.segment_lengths)[:-1]
        x = (x - x[0]) / (x[-1] - x[0]) if N > 1 else np.zeros(1)
        radius = (arm.radii[:-1] + arm.radii[1:]) / 2
        K = np.zeros((W, N, 3))
        C = np.zeros_like(K)
        params = np.zeros(W * N, dtype=Joint.numpy_dtype())
        branches = np.zeros((*self.branches.shape, 2))
        gains = np.ones((*self.gains.shape, 2))
        weights = np.ones(self.weights.shape)
        for w, cfg in enumerate(configs):
            m = cfg["mechanics"]
            mat = cfg["viscoelasticity"]
            p = cfg["plasticity"]
            pres = m.get("presliding", {})
            if pres:
                lo, hi = pres["transition_n"]
                if (
                    not 0 <= lo < hi
                    or pres["stiffness_ratio"] <= 0
                    or pres["preload_n"] < 0
                    or pres["breakaway_gain"] < 0
                ):
                    raise ValueError("Invalid presliding parameters")
            else:
                lo, hi = 0.0, 1.0
            gains[w, :, 1] = m.get("tendon_gains", 1.0)
            gains[w, :, 0] = pres.get("tendon_gains", gains[w, :, 1])
            e = cfg["elasticity"]
            E = np.asarray(e.get("youngs_modulus_pa", 1.0e6))
            shape = (1 + (m.get("distal_bend_ratio", 1) - 1) * x) * m.get(
                "joint_bend_scales", 1.0
            )
            xy = np.sqrt(m.get("bend_xy_ratio", 1.0))
            bend = 2 * E * shape / arm.bending_compliance
            shear = e.get(
                "shear_modulus_pa", E / (2 * (1 + e.get("poisson_ratio", 0.5)))
            )
            K[w, :, 0] = bend * xy
            K[w, :, 1] = bend / xy
            K[w, :, 2] = m.get("twist_stiffness", 2 * shear / arm.torsion_compliance)
            C[w] = cfg["solver"].get("joint_damping", 0.15) + K[w] * m.get(
                "damping_time_s", 0.0
            )
            rows = params[w * N : (w + 1) * N]
            rows["threshold"] = np.radians(p.get("yield_angle_deg", [2.5, 2.5, 8.0]))
            rows["threshold"][:, :2] *= (m.get("spatial_yield_ratio", 1.0) ** x)[
                :, None
            ]
            rate = (
                p.get("plastic_rate_s_inv", 6.0)
                if p.get("model", "none") == "angular"
                else 0.0
            )
            rows["flow"] = -np.expm1(
                -arm.dt * rate * m.get("distal_rate_ratio", 1.0) ** x
            )
            rows["exponent"] = (
                p.get("plastic_exponent", 1.0) * m.get("tip_flow_exponent", 1.0) ** x
            )
            rows["spread"] = p.get("bend_yield_spread", 0.0)
            rows["radial"] = int(p.get("radial_bend_yield", False))
            rows["soften"] = (
                p.get("softening_max", 0.0) if p.get("model") == "angular" else 0.0
            )
            rows["aspect"] = (
                2
                * radius
                / (arm.segment_lengths[:-1] + arm.segment_lengths[1:])
                / p.get("softening_strain", 1.0)
            )
            rows["fold"] = np.radians(
                m.get("fold_base_deg", 90.0) * (1 - x) + m.get("fold_tip_deg", 90.0) * x
            )
            rows["fold_gain"] = m.get("fold_gain", 0.0)
            rows["transient"] = m.get("fold_transient_ratio", 0.0)
            rows["friction"] = (
                radius
                * m.get("breakaway_gain", 0.0)
                * m.get("distal_breakaway_ratio", 1.0) ** x
            )
            rows["sliding"] = p.get("sliding_threshold_ratio", 1.0)
            rows["contact"] = pres.get("stiffness_ratio", 0.0)
            rows["preload"] = pres.get("preload_n", 0.0)
            rows["contact_gain"] = (
                radius
                * pres.get("breakaway_gain", 0.0)
                * pres.get("distal_ratio", 1.0) ** x
            )
            rows["lower"], rows["upper"] = lo, hi
            if mat.get("model") == "maxwell":
                if (
                    len(mat["branch_stiffness"]) != len(mat["relaxation_time"])
                    or len(mat["branch_stiffness"]) != len(branches)
                    or not len(branches)
                ):
                    raise ValueError("Expected matching Maxwell branch arrays")
                for b, (k, tau) in enumerate(
                    zip(mat["branch_stiffness"], mat["relaxation_time"])
                ):
                    if k < 0 or tau <= 0:
                        raise ValueError("Invalid Maxwell branch")
                    r = arm.dt / (tau * m.get("distal_relaxation_ratio", 1.0) ** x)
                    branches[b, w * N : (w + 1) * N, 0] = np.exp(-r)
                    branches[b, w * N : (w + 1) * N, 1] = (
                        2
                        * k
                        / arm.bending_compliance
                        * shape
                        * m.get("distal_memory_ratio", 1.0) ** x
                        * (-np.expm1(-r) / r)
                    )
            if mat.get("model") == "fractional":
                alpha = mat["alpha"]
                if (
                    not 0 < alpha < 1
                    or mat["coefficient"] < 0
                    or mat["history_seconds"] < arm.dt
                ):
                    raise ValueError("Invalid fractional material")
                rows["fractional"] = (
                    2 * mat["coefficient"] / arm.bending_compliance * arm.dt ** (-alpha)
                )
                weights[w, 1:] = np.cumprod(
                    1 - (alpha + 1) / np.arange(1, weights.shape[1])
                )
        if (
            not np.isfinite(K).all()
            or (K[:, :, :2] <= 0).any()
            or (K[:, :, 2] < 0).any()
            or (C < 0).any()
            or (gains < 0).any()
            or (params["threshold"] <= 0).any()
            or (params["flow"] < 0).any()
            or (params["spread"] >= 1).any()
        ):
            raise ValueError("Invalid drive, yield or tendon parameters")
        self.params.assign(wp.array(params, dtype=Joint, device=arm.model.device))
        self.gains.assign(wp.array(gains, dtype=wp.vec2, device=arm.model.device))
        if branches.size:
            self.branch_params.assign(
                wp.array(branches, dtype=wp.vec2, device=arm.model.device)
            )
        if weights.size:
            self.weights.assign(weights.astype(np.float32))
        arm.model.joint_target_ke.assign(K.astype(np.float32).ravel())
        arm.model.joint_target_kd.assign(C.astype(np.float32).ravel())

    def apply(self, q):
        arm = self.arm
        wp.launch(
            update,
            dim=self.count * self.worlds,
            inputs=[
                self.count,
                arm.dt,
                arm.joint_limit,
                int(arm.joint_loads is None and arm.apply_body_loads is None),
                self.params,
                self.history,
                self.coords,
                q,
                arm.state_0.body_q,
                self.forces,
                self.guides,
                self.gains,
                arm.model.joint_target_ke,
                arm.model.joint_target_kd,
                self.branch_params,
                self.branches,
                self.weights,
                self.samples,
                self.cursor,
                self.external,
                arm.control.joint_target_q,
                arm.control.joint_f,
            ],
            device=arm.model.device,
        )
        if self.samples.size:
            wp.launch(increment, dim=1, inputs=[self.cursor], device=arm.model.device)
