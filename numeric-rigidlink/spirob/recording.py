"""Read-only state snapshots; recording never advances material history."""

from pathlib import Path

import numpy as np

from rotations import rotation_exp, rotation_log
from spirob.data import BRANCH_STATE_SCHEMA, JOINT_STATE_SCHEMA


class StateRecorder:
    def __init__(self):
        self.frames = []

    def __call__(self, time, robot, tensions):
        poses = robot.state_0.body_q.numpy()[robot.body_indices]
        orientation = poses[:, 3:]
        ends = robot.link_endpoints(poses)
        if robot.integration == "xpbd":
            import newton

            newton.eval_ik(robot.model, robot.state_0, robot.plot_q, robot.plot_qd)
            rotation = robot.plot_q.numpy().reshape(-1, 3)
        else:
            rotation = robot.state_0.joint_q.numpy().reshape(-1, 3)
        law = robot.material
        h = law.history.numpy()
        params = law.params.numpy()
        reference = rotation_exp(h["reference"])
        strain = rotation - h["reference"]
        lengths = robot.segment_lengths
        radius_per_length = (robot.radii[:-1] + robot.radii[1:]) / (
            lengths[:-1] + lengths[1:]
        )
        loss = params["soften"] * (-np.expm1(-h["peak"]))
        equilibrium = robot.model.joint_target_ke.numpy().reshape(-1, 3) * strain
        equilibrium[:, :2] *= 1 - loss[:, None]
        memory = h["memory"]
        branches = law.branches.numpy()
        internal_rotation = np.zeros_like(branches)
        if branches.size:
            decay, gain = np.moveaxis(law.branch_params.numpy(), -1, 0)
            ratio = -np.log(np.maximum(decay, 1e-30))
            k = gain * (ratio / np.maximum(1 - decay, 1e-30))
            np.divide(
                branches, k[..., None], out=internal_rotation, where=k[..., None] > 0
            )
        yield_angle = params["threshold"]
        hardening = np.zeros_like(strain)
        accumulated_flow = h["accumulated"]
        softening_history = h["peak"]
        joint_length = (lengths[:-1] + lengths[1:]) / 2
        self.frames.append(
            dict(
                time=float(time),
                ends=ends.copy(),
                orientation=orientation.copy(),
                rotation=rotation.copy(),
                strain=strain.copy(),
                reference=reference.copy(),
                curvature=strain / joint_length[:, None],
                surface_strain=np.linalg.norm(strain[:, :2], axis=1)
                * radius_per_length,
                equilibrium=equilibrium.copy(),
                memory=memory.copy(),
                branches=branches.copy(),
                softening=loss.copy(),
                yield_angle=yield_angle,
                hardening_back_angle=hardening,
                accumulated_plastic_flow=accumulated_flow,
                softening_history=softening_history,
                branch_internal_rotation=internal_rotation,
                stop_memory=h["stop"].copy(),
                tensions=np.array(tensions, copy=True),
            )
        )

    def arrays(self):
        if not self.frames:
            raise ValueError("No state frames were recorded")
        return {
            key: np.asarray([frame[key] for frame in self.frames])
            for key in self.frames[0]
        }

    def save(self, prefix):
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        data = self.arrays()
        np.savez_compressed(str(prefix) + "_states.npz", **data)
        plastic = rotation_log(data["reference"])

        def rows():
            for frame, time in enumerate(data["time"]):
                for joint in range(data["strain"].shape[1]):
                    yield (
                        time,
                        joint + 1,
                        *data["rotation"][frame, joint],
                        *data["strain"][frame, joint],
                        *data["reference"][frame, joint],
                        *plastic[frame, joint],
                        *data["curvature"][frame, joint],
                        data["surface_strain"][frame, joint],
                        *data["equilibrium"][frame, joint],
                        *data["memory"][frame, joint],
                        data["softening"][frame, joint],
                    )

        JOINT_STATE_SCHEMA.write(str(prefix) + "_joint_states.csv", rows())

        def branch_rows():
            for frame, time in enumerate(data["time"]):
                for branch in range(data["branches"].shape[1]):
                    for joint in range(data["strain"].shape[1]):
                        yield (
                            time,
                            joint + 1,
                            branch + 1,
                            *data["branches"][frame, branch, joint],
                        )

        BRANCH_STATE_SCHEMA.write(str(prefix) + "_branch_states.csv", branch_rows())
        return data
