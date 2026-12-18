"""Clone live physics and internal history into independent prediction worlds."""

import newton
import numpy as np
import warp as wp

from simulation import build_simulation
from spirob.materials.warp_joint import History


@wp.kernel
def copy_world(
    q: wp.array(dtype=float),
    qd: wp.array(dtype=float),
    history: wp.array(dtype=History),
    dst_q: wp.array(dtype=float),
    dst_qd: wp.array(dtype=float),
    dst_history: wp.array(dtype=History),
):
    i = wp.tid()
    joint = i % history.shape[0]
    dst_history[i] = history[joint]
    for axis in range(3):
        dst_q[3 * i + axis] = q[3 * joint + axis]
        dst_qd[3 * i + axis] = qd[3 * joint + axis]


@wp.kernel
def tip_positions(
    poses: wp.array(dtype=wp.transform),
    links: int,
    half_length: float,
    result: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    result[i] = wp.transform_point(
        poses[(i + 1) * links - 1], wp.vec3(0.0, 0.0, -half_length)
    )


@wp.kernel
def repeat_rows(src: wp.array2d(dtype=wp.vec3), dst: wp.array2d(dtype=wp.vec3)):
    row, col = wp.tid()
    dst[row, col] = src[row, col % src.shape[1]]


def branch_from(source, count, branch=None, config=None):
    if source.worlds != 1 or source.integration != "implicit":
        raise ValueError("Expected one live force world")
    if branch is None or branch.worlds != count:
        branch = build_simulation(config or source.config, worlds=count)
    with wp.ScopedDevice(source.model.device):
        a, b = source.material, branch.material
        wp.launch(
            copy_world,
            dim=b.history.size,
            inputs=[
                source.state_0.joint_q,
                source.state_0.joint_qd,
                a.history,
                branch.state_0.joint_q,
                branch.state_0.joint_qd,
                b.history,
            ],
        )
        newton.eval_fk(
            branch.model,
            branch.state_0.joint_q,
            branch.state_0.joint_qd,
            branch.state_0,
        )
        wp.copy(b.cursor, a.cursor)
        for src, dst in [(a.samples, b.samples), (a.branches, b.branches)]:
            if dst.size:
                wp.launch(repeat_rows, dim=dst.shape, inputs=[src, dst])
        for name in ("applied_tensions", "ramp_start", "ramp_target", "ramp_elapsed"):
            np.copyto(getattr(branch, name), getattr(source, name))
        branch.sim_time = source.sim_time
    return branch


def tips(robot):
    result = wp.empty(robot.worlds, dtype=wp.vec3, device=robot.model.device)
    wp.launch(
        tip_positions,
        dim=robot.worlds,
        inputs=[
            robot.state_0.body_q,
            robot.n,
            float(robot.link_half_lengths[-1]),
            result,
        ],
        device=robot.model.device,
    )
    return result.numpy().copy()
