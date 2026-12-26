"""Implicit finite-cylinder constraints for a single Newton VFP articulation."""

import warp as wp
from solvers.vfp_material import rotation, vec


@wp.func
def distance(p: wp.vec3, center: wp.vec3, axis: wp.vec3, r: float, h: float):
    v = p - center
    z = wp.dot(v, axis)
    radial = v - z * axis
    n = wp.normalize(radial)
    a = axis * wp.where(z < 0.0, -1.0, 1.0)
    side = wp.length(radial) - r
    cap = wp.abs(z) - h
    if side > 0.0 and cap > 0.0:
        d = n * side + a * cap
        return wp.length(d), wp.normalize(d)
    if side > cap:
        return side, n
    return cap, a


@wp.func
def closest(
    pose: wp.transform,
    half: float,
    r: float,
    center: wp.vec3,
    axis: wp.vec3,
    radius: float,
    height: float,
    broad: bool,
):
    up = wp.quat_rotate(wp.transform_get_rotation(pose), wp.vec3(0.0, 0.0, 1.0))
    p = wp.transform_get_translation(pose) - up * wp.max(0.0, 0.58 * r - half)
    gap, n = distance(p, center, axis, radius, height)
    if broad and gap > 1.2 * r + 0.006:
        return p, n, gap
    # Support of the four rings of the tapered link, including the tip cap.
    heights = wp.vec4(-0.58, -0.45, 0.17, 0.58)
    widths = wp.vec4(0.21, 1.0 - 0.046 * 0.62, 1.0, 0.22)
    for it in range(14):
        axial = wp.dot(-n, up)
        lateral = -n - up * axial
        length = wp.length(lateral)
        best = int(0)
        for k in range(1, 4):
            if (
                axial * (heights[k] - heights[best])
                + length * (widths[k] - widths[best])
                > 0.0
            ):
                best = k
        step = (
            wp.transform_get_translation(pose)
            - up * wp.max(0.0, 0.58 * r - half)
            + r * (up * heights[best] + wp.normalize(lateral) * widths[best])
            - p
        )
        if wp.dot(step, n) > -1.0e-7:
            break
        g, end = distance(p + step, center, axis, radius, height)
        if wp.dot(step, end) <= 0.0:
            p += step
        else:
            lo = float(0.0)
            hi = float(1.0)
            for j in range(12):
                mid = (lo + hi) * 0.5
                d, m = distance(p + step * mid, center, axis, radius, height)
                if wp.dot(step, m) < 0.0:
                    lo = mid
                else:
                    hi = mid
            p += step * ((lo + hi) * 0.5)
        gap, n = distance(p, center, axis, radius, height)
    return p, n, gap


@wp.kernel
def rows(
    poses: wp.array(dtype=wp.transform),
    lengths: wp.array(dtype=float),
    radii: wp.array(dtype=float),
    center: wp.vec3,
    axis: wp.vec3,
    radius: float,
    half: float,
    L: wp.array(dtype=float),
    dt: float,
    gaps: wp.array(dtype=float),
    J: wp.array2d(dtype=wp.vec3),
    R: wp.array2d(dtype=wp.vec3),
    scale: wp.array(dtype=wp.vec3),
    dynamic: bool,
):
    world = wp.tid() // 19
    link = wp.tid() % 19 + 1
    i = 20 * world + link
    base = 57 * 57 * world
    p, n, gap = closest(
        poses[i], 0.5 * lengths[link], radii[link], center, axis, radius, half, True
    )
    gaps[i] = gap
    if gap > 0.004:
        return
    t = wp.normalize(
        wp.cross(
            n,
            wp.where(
                wp.abs(n[2]) < 0.8, wp.vec3(0.0, 0.0, 1.0), wp.vec3(1.0, 0.0, 0.0)
            ),
        )
    )
    u = wp.cross(n, t)
    # Newton ball coordinates are expressed in the parent frame.
    for j in range(19):
        origin = wp.transform_point(
            poses[20 * world + j], wp.vec3(0.0, 0.0, -0.5 * lengths[j])
        )
        for k in range(3):
            e = wp.vec3(0.0)
            e[k] = 1.0
            frame = wp.where(dynamic, j, j + 1)
            v = wp.cross(
                wp.quat_rotate(wp.transform_get_rotation(poses[20 * world + frame]), e),
                p - origin,
            )
            J[i, 3 * j + k] = wp.where(
                j < link,
                wp.vec3(wp.dot(n, v), wp.dot(t, v), wp.dot(u, v)),
                wp.vec3(0.0),
            )
    # Displacement response dt^2 (L L^T)^-1 J^T, three directions at once.
    for j in range(57):
        s = J[i, j] * (dt * dt)
        for k in range(j):
            s -= R[i, k] * L[base + 57 * j + k]
        R[i, j] = s / L[base + 58 * j]
    diag = wp.vec3(0.0)
    for j in range(56, -1, -1):
        s = R[i, j]
        for k in range(j + 1, 57):
            s -= R[i, k] * L[base + 57 * k + j]
        R[i, j] = s / L[base + 58 * j]
        diag += wp.cw_mul(J[i, j], R[i, j])
    scale[i] = diag


@wp.kernel
def project(
    gaps: wp.array(dtype=float),
    J: wp.array2d(dtype=wp.vec3),
    R: wp.array2d(dtype=wp.vec3),
    scale: wp.array(dtype=wp.vec3),
    mu: float,
    dt: float,
    qd: wp.array(dtype=float),
    forces: wp.array(dtype=wp.vec3),
    soft: float,
):
    world = wp.tid()
    for j in range(20):
        forces[20 * world + j] = wp.vec3(0.0)
    for it in range(48):
        change = float(0.0)
        for ix in range(1, 20):
            link = wp.where(it % 2 == 0, ix, 20 - ix)
            i = world * 20 + link
            if gaps[i] > 0.004:
                continue
            old = forces[i]
            diag = scale[i]
            d = wp.vec3(0.0)
            cross = wp.vec3(0.0)
            for k in range(3 * link):
                d += J[i, k] * (dt * qd[57 * world + k])
                cross += J[i, k] * R[i, k][0]
            fn = wp.max(
                0.0, old[0] - (gaps[i] + d[0] + soft * old[0]) / (diag[0] + soft)
            )
            d += cross * (fn - old[0])
            rho = 1.0 / wp.max(1.0e-12, diag[1] + diag[2])
            tang = wp.vec2(old[1] - rho * d[1], old[2] - rho * d[2])
            tang *= wp.min(1.0, fn * mu / wp.max(1.0e-12, wp.length(tang)))
            f = wp.vec3(fn, tang[0], tang[1])
            diff = f - old
            change = wp.max(change, wp.length(diff))
            if wp.length(diff) > 0.0:
                for k in range(57):
                    qd[57 * world + k] += wp.dot(R[i, k], diff) / dt
            forces[i] = f
        if change < 1.0e-5:
            break


@wp.kernel
def correct(
    q: wp.array(dtype=float),
    qd: wp.array(dtype=float),
    dt: float,
    out: wp.array(dtype=float),
    dynamic: bool,
):
    i = wp.tid()
    v = vec(qd, 3 * i) * dt
    inc = wp.quat_from_axis_angle(wp.normalize(v), wp.length(v))
    r = wp.normalize(wp.where(dynamic, inc * rotation(q, i), rotation(q, i) * inc))
    for j in range(4):
        out[4 * i + j] = r[j]


class CylinderContact:
    def __init__(self, asset, radii, worlds=1):
        self.worlds = worlds
        self.params = [
            wp.vec3(*asset.position),
            wp.vec3(*asset.rotation.apply([0, 0, 1])),
            asset.radius_mm * 0.001,
            asset.height_mm * 0.0005,
        ]
        self.mu = asset.friction
        self.stiffness = 20000.0
        self.radii = wp.array(radii, dtype=float)
        self.buffers = [
            wp.zeros(20 * worlds, dtype=float),
            wp.empty((20 * worlds, 57), dtype=wp.vec3),
            wp.empty((20 * worlds, 57), dtype=wp.vec3),
            wp.empty(20 * worlds, dtype=wp.vec3),
        ]
        self.forces = wp.zeros(20 * worlds, dtype=wp.vec3)

    def solve(self, s, out, lengths, L, dt, dynamic):
        wp.launch(
            rows,
            19 * self.worlds,
            inputs=[
                s.body_q,
                lengths,
                self.radii,
                *self.params,
                L,
                dt,
                *self.buffers,
                dynamic,
            ],
        )
        wp.launch(
            project,
            self.worlds,
            inputs=[
                *self.buffers,
                self.mu,
                dt,
                out.joint_qd,
                self.forces,
                1.0 / self.stiffness,
            ],
        )
        wp.launch(
            correct,
            19 * self.worlds,
            inputs=[s.joint_q, out.joint_qd, dt, out.joint_q, dynamic],
        )


@wp.kernel
def diagonal(armature: wp.array(dtype=float), L: wp.array(dtype=float)):
    i = wp.tid()
    L[i * 58] = wp.sqrt(armature[i])


@wp.kernel
def surfaces(
    ends: wp.array2d(dtype=wp.transform),
    radii: wp.array(dtype=float),
    lengths: wp.array(dtype=float),
    center: wp.vec3,
    axis: wp.vec3,
    radius: float,
    half: float,
    result: wp.array3d(dtype=float),
):
    frame, i = wp.tid()
    prev = wp.vec3(0.0)
    if i > 0:
        prev = wp.transform_get_translation(ends[frame, i - 1])
    end = ends[frame, i]
    pose = wp.transform(
        (prev + wp.transform_get_translation(end)) * 0.5, wp.transform_get_rotation(end)
    )
    p, n, g = closest(
        pose, 0.5 * lengths[i], radii[i], center, axis, radius, half, False
    )
    for j in range(3):
        result[frame, i, j] = p[j]
        result[frame, i, 3 + j] = n[j]
    result[frame, i, 6] = g
