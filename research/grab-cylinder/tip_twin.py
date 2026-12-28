"""Prepare dynamic tip sensitivities and compare paired Newton/Warp executions."""
from time import perf_counter

import numpy as np

from goals import DELAY, WARM, forces
from plant import Arm
from policy import MOTOR
from preview import tip_ball
from rig_plan import scene, warm_start, motor_forces
from tip_feedback import Tracker

STRIDE = 8
HORIZON = 16
SUB = 4


def linearize(arm, cfg, table, trial):
    """Branch from nominal plastic states. Include pending motor commands in each step."""
    f = motor_forces(table)
    ticks = np.arange(0, trial["release"], STRIDE)
    states, poses = [], []
    for k in range(0, len(table), STRIDE):
        if k < trial["release"]:
            states.append(arm.state)
        p, _ = arm.advance(f[SUB*k:SUB*(k+STRIDE)])
        poses.append(p[SUB-1::SUB])
    nominal_poses = np.concatenate(poses)
    ref = tip_ball(nominal_poses, cfg)
    # Compare each signed, one-sided step to a nominal branch of equal length.
    # Use the same delayed interpolation as physical-profile previews.
    step = MOTOR["force_kgf_per_step"]
    history = np.vstack((WARM[-DELAY-1:]*step, table, np.tile(table[-1], (HORIZON, 1))))
    jac = []
    for start in range(0, len(ticks), 8):
        commands, initial, changes = [], [], []
        for k, state in zip(ticks[start:start+8], states[start:start+8], strict=True):
            prior = history[k:k+DELAY+1] / step
            nominal = history[k+DELAY+1:k+DELAY+1+HORIZON]
            delta = np.where(nominal.max(axis=0) > 3.45, -.05, .05)
            changes.append(delta)
            for offset in np.vstack((np.zeros(6), np.diag(delta))):
                commands.append(forces(np.maximum(nominal+offset, 0)/step, prior))
                initial.append(state)
        runs, _ = arm.branch(initial, commands)
        end = np.stack([p[-1] for p, _ in runs])
        xyz = tip_ball(end, cfg).reshape(-1, 7, 3)
        jac.extend(((xyz[:, 1:]-xyz[:, :1])/np.array(changes)[:, :, None]).transpose(0, 2, 1))
    return dict(ticks=ticks.tolist(), reference_mm=ref.round(5).tolist(),
                frames_mm=(nominal_poses[::3, :, :3]*1000).round(2).tolist(),
                jacobian=np.array(jac).round(5).tolist())


def compare(cfg, geom, table, trial, plan, scales, stiffness):
    """Same initial state, load calibration, sensor noise and lag for both modes."""
    arm = Arm(scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"), stiffness=stiffness)
    warm_start(arm, cfg.get("rest_bends"))
    ref = np.asarray(plan["reference_mm"])
    step = MOTOR["force_kgf_per_step"]
    noise = np.random.default_rng(19).normal(0, .5, ref.shape)
    result = {}
    for mode in ("feedforward", "tracking"):
        robot = arm.fork()
        ctrl = Tracker(plan, len(table), trial, cfg["target_limit_kgf"])
        history = WARM[-DELAY-1:].copy()
        tips, corrections = [], []
        for k, row in enumerate(table):
            command = row
            if mode == "tracking":
                tip = tips[-2] + noise[k] if k >= 2 else None
                command, _ = ctrl.update(k, row, tip, 2/60, 1/60)
            corrections.append(abs(command-row).max())
            applied = command * scales / step
            f = forces(applied[None], history)
            history = np.vstack((history[1:], applied))
            poses, _ = robot.advance(f)
            tips.append(tip_ball(poses[-1:], cfg)[0])
        error = np.linalg.norm(np.array(tips)-ref, axis=1)
        h, r = trial["hold"], trial["release"]
        def rms(x):
            return float(np.sqrt(np.mean(x*x)))
        result[mode] = dict(rms_mm=rms(error), approach_mm=rms(error[:h]),
                            hold_mm=rms(error[h:r]), release_mm=rms(error[r:]),
                            peak_mm=float(error.max()), correction_kgf=float(max(corrections)))
    return result


def prepare(cfg, geom, targets, trial, settings, benchmark=False):
    start = perf_counter()
    table = np.asarray(targets)
    arm = Arm(scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
    warm_start(arm, cfg.get("rest_bends"))
    plan = linearize(arm, cfg, table, trial)
    plan["settings"] = settings
    result = dict(seconds=perf_counter()-start, device=arm.device)
    if benchmark:
        for label, scales, stiffness in [
            ("matched", np.ones(6), 20000.),
            ("weaker", np.full(6, .90), 16000.),
            ("mixed", np.array([1.1, .9, 1.1, .9, 1.1, .9]), 24000.),
        ]:
            result[label] = compare(cfg, geom, table, trial, plan, scales, stiffness)
    else:
        result["tracking"] = plan
    return result
