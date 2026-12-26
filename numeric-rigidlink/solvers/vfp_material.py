"""December 20 VFP material update for Newton ball joints (SI, XYZW)."""

import warp as wp

# Offsets in the checksum-verified December Model + Settings record.
PARENT, CHILD, K = 59, 401, 743
LEVER, FOLD, STOP, ASPECT, MEMORY = 800, 819, 838, 857, 876
YIELD, RATE, POWER, INVTAU = 895, 952, 1009, 1028
RATIO, SOFT, SPREAD, EXPONENT, TAU, FOLD_RATIO, SLIDE = (
    1142,
    1144,
    1145,
    1146,
    1147,
    1148,
    1149,
)
HIGH, LOW, START, END, PRELOAD, LIMIT, SPRING, DAMPING = (
    1150,
    1156,
    1162,
    1163,
    1164,
    1165,
    1184,
    1222,
)


@wp.func
def vec(a: wp.array(dtype=float), i: int):
    return wp.vec3(a[i], a[i + 1], a[i + 2])


@wp.func
def rotation(a: wp.array(dtype=float), i: int):
    return wp.quat(vec(a, i * 4), a[i * 4 + 3])


@wp.func
def logq(q: wp.quat):
    v = wp.vec3(q[0], q[1], q[2])
    s = wp.length(v)
    if s < 1.0e-10:
        return 2.0 * v
    return v * (2.0 * wp.atan2(s, wp.abs(q[3])) * wp.sign(q[3]) / s)


@wp.func
def bend(v: wp.vec3):
    return wp.sqrt(v[0] * v[0] + v[1] * v[1])


@wp.func
def plastic(e: float, y: float, flow: float, power: float):
    if e > y:
        return wp.min(e - y, flow * y * wp.pow((e - y) / y, power))
    return 0.0


@wp.func
def maxwell(c: wp.array(dtype=float), dt: float, idx: int):
    t = dt * vec(c, idx)
    return wp.vec3(wp.exp(-t[0]), wp.exp(-t[0]), wp.exp(-t[2]))


@wp.func
def gain(c: wp.array(dtype=float), dt: float, idx: int, decay: wp.vec3):
    t = dt * vec(c, idx)
    return wp.cw_div(wp.vec3(1.0) - decay, wp.vec3(t[0], t[0], t[2]))


@wp.kernel
def prepare(
    c: wp.array(dtype=float),
    q: wp.array(dtype=float),
    qd: wp.array(dtype=float),
    poses: wp.array(dtype=wp.transform),
    f: wp.array(dtype=float),
    dt: float,
    ref: wp.array(dtype=wp.quat),
    history: wp.array2d(dtype=wp.vec3),
    force: wp.array(dtype=float),
    armature: wp.array(dtype=float),
    extra: wp.array(dtype=float),
    held: wp.array2d(dtype=float),
    profile: wp.array(dtype=float),
    dynamic: bool,
):
    joint = wp.tid()
    i = joint % 19
    world = joint // 19
    r = rotation(q, joint)
    # Gravity is included here for the friction return map. Model gravity is zero.
    origin = wp.transform_point(poses[20 * world + i], wp.vec3(0.0, 0.0, -0.5 * c[i]))
    total = wp.vec3(0.0)
    for j in range(i + 1, 20):
        total += wp.transform_get_translation(poses[20 * world + j]) * c[20 + j]
    lever = total - origin * c[40 + i]
    moment = wp.quat_rotate_inv(
        wp.transform_get_rotation(poses[20 * world + i + 1]),
        wp.vec3(-lever[1], lever[0], 0.0),
    )
    peak = float(0.0)
    for t in range(6):
        peak = wp.max(peak, f[6 * world + t])
    u = wp.clamp((peak - c[START]) / (c[END] - c[START]), 0.0, 1.0)
    blend = u * u * (3.0 - 2.0 * u)
    vfr = wp.clamp((peak - c[START] - extra[0]) / (c[END] - c[START]), 0.0, 1.0)
    mu = vfr * vfr * (3.0 - 2.0 * vfr)
    compression = float(0.0)
    for t in range(6):
        offset = 18 * i + 3 * t
        child = vec(c, CHILD + offset)
        direction = wp.quat_rotate_inv(r, vec(c, PARENT + offset)) - child
        excess = wp.max(0.0, f[6 * world + t] - 0.980665)
        width = extra[3] * excess
        held[joint, t] = wp.clamp(
            held[joint, t], f[6 * world + t] - width, f[6 * world + t] + width
        )
        gain_t = (1.0 - blend) * c[LOW + t] + blend * c[HIGH + t] * (
            1.0 + extra[5] + extra[7 + t]
        )
        loss_t = (
            gain_t
            * (1.0 - blend)
            * (f[6 * world + t] - held[joint, t] + extra[4] * excess)
        )
        pull = wp.normalize(direction) * (
            f[6 * world + t] * gain_t - profile[i] * loss_t
        )
        moment += wp.cross(child, pull)
        compression += pull[2]
    compression = wp.max(0.0, compression)
    # History columns: peak/closure/memory, strain, two Maxwell modes,
    # presliding friction, sliding direction and pre-integration elastic strain.
    old = history[joint, 0]
    z = wp.quat_rotate_inv(r, wp.vec3(0.0, 0.0, 1.0))
    cl = wp.max(0.0, wp.atan2(bend(z), z[2]) - c[FOLD + i])
    mem = float(0.0)
    if cl > 0.0:
        sd = wp.exp(-dt / c[TAU])
        mem = sd * old[2] + (1.0 - sd) * c[TAU] / dt * (cl - old[1])
        moment -= wp.vec3(z[1], -z[0], 0.0) * (
            c[STOP + i] * wp.max(0.0, cl + c[FOLD_RATIO] * mem) / bend(z)
        )
    maximum = wp.max(old[0], bend(logq(r)) * c[ASPECT + i])
    history[joint, 0] = wp.vec3(maximum, cl, mem)
    loss = c[SOFT] * (1.0 - wp.exp(-maximum))
    strain = history[joint, 1]
    rad = bend(strain)
    y = c[YIELD + 3 * i]
    flow = 1.0 - wp.exp(-dt * c[RATE + 3 * i])
    step = 0.5 * (
        plastic(rad, y * (1.0 - c[SPREAD]), flow, c[POWER + i])
        + plastic(rad, y * (1.0 + c[SPREAD]), flow, c[POWER + i])
    )
    twist = wp.sign(strain[2]) * plastic(
        wp.abs(strain[2]),
        c[YIELD + 3 * i + 2],
        1.0 - wp.exp(-dt * c[RATE + 3 * i + 2]),
        c[EXPONENT],
    )
    e = strain
    if step > 0.0 or twist != 0.0:
        inc = wp.vec3(strain[0], strain[1], 0.0) * (
            step / wp.max(rad, 1.0e-15)
        ) + wp.vec3(0.0, 0.0, twist)
        ref[joint] = wp.normalize(
            ref[joint] * wp.quat_from_axis_angle(wp.normalize(inc), wp.length(inc))
        )
        e = logq(wp.quat_inverse(ref[joint]) * r)
    history[joint, 6] = e
    transient = wp.vec3(0.0)
    tangent = wp.vec3(0.0)
    for b in range(2):
        idx = INVTAU + 57 * b + 3 * i
        d = maxwell(c, dt, idx)
        g = gain(c, dt, idx, d)
        h = wp.cw_mul(d, history[joint, 2 + b]) + wp.cw_mul(g, e - strain)
        history[joint, 2 + b] = h
        transient += h * c[RATIO + b]
        tangent += g * c[RATIO + b]
    k = vec(c, K + 3 * i)
    memory = wp.vec3(c[MEMORY + i], c[MEMORY + i], 1.0)
    elastic = wp.vec3(1.0 - loss, 1.0 - loss, 1.0)
    stiffness = wp.cw_mul(
        k, elastic + wp.vec3(c[DAMPING] / dt) + wp.cw_mul(memory, tangent)
    )
    net = moment - wp.cw_mul(k, wp.cw_mul(elastic, e) + wp.cw_mul(memory, transient))
    bound = c[LIMIT + i] * wp.sqrt(compression * compression + c[PRELOAD] * c[PRELOAD])
    a = wp.vec3(
        c[SPRING + 2 * i] / stiffness[0], c[SPRING + 2 * i + 1] / stiffness[1], 0.0
    )
    a *= 1.0 + extra[1] * (1.0 - mu)
    bound *= 1.0 + extra[2] * (1.0 - mu)
    trial = wp.cw_div(history[joint, 4] + wp.cw_mul(a, net), wp.vec3(1.0) + a)
    trial *= wp.min(1.0, bound / wp.max(bend(trial), 1.0e-15))
    cap = c[LEVER + i] * compression * (1.0 + extra[6])
    prev = history[joint, 5]
    fx = cap * wp.where(prev[0] * net[0] > 0.0, c[SLIDE], 1.0)
    fy = cap * wp.where(prev[1] * net[1] > 0.0, c[SLIDE], 1.0)
    capped = wp.vec3(wp.clamp(net[0], -fx, fx), wp.clamp(net[1], -fy, fy), 0.0)
    history[joint, 5] = net - capped
    history[joint, 4] = trial * (1.0 - mu) + capped * mu
    # Newton BALL velocities use the parent frame. Use the diagonal of
    # R K R^T for the implicit mass and the full rotated velocity term.
    vel = wp.quat_rotate_inv(r, vec(qd, 3 * joint))
    torque = wp.quat_rotate(r, net - history[joint, 4] - wp.cw_mul(stiffness, vel) * dt)
    if not dynamic:
        torque = wp.cw_div(net - history[joint, 4], stiffness) / dt
    for j in range(3):
        axis = wp.vec3(0.0)
        axis[j] = 1.0
        v = wp.quat_rotate_inv(r, axis)
        armature[3 * joint + j] = (
            dt
            * dt
            * wp.where(dynamic, wp.dot(v, wp.cw_mul(stiffness, v)), stiffness[j])
        )
        force[3 * joint + j] = torque[j]


@wp.kernel
def finish(
    c: wp.array(dtype=float),
    q: wp.array(dtype=float),
    dt: float,
    ref: wp.array(dtype=wp.quat),
    history: wp.array2d(dtype=wp.vec3),
):
    joint = wp.tid()
    i = joint % 19
    e = logq(wp.quat_inverse(ref[joint]) * rotation(q, joint))
    history[joint, 1] = e
    for b in range(2):
        idx = INVTAU + 57 * b + 3 * i
        g = gain(c, dt, idx, maxwell(c, dt, idx))
        history[joint, 2 + b] += wp.cw_mul(g, e - history[joint, 6])
