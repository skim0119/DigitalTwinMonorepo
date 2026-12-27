"""Offline tension primitives and independent Newton/Warp replays."""

import base64
from io import BytesIO
from time import perf_counter

import numpy as np

import goals
from plant import Arm
from policy import MOTOR, NEWTONS_PER_KGF, observe
from posture import HZ, seeded
from rig import POINT_SLEW, POINT_TARGET, PRELOAD, RATE
from rig_plan import scene

STEP = MOTOR["force_kgf_per_step"]
SLEW = int(POINT_SLEW / RATE / STEP)
SUB = HZ // RATE
REST = np.full(6, PRELOAD)


def controls(path, initial=REST):
    """Six loads in kgf plus minimum segment duration in seconds per row."""
    path = np.asarray(path, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 7 or not len(path)
            or not np.isfinite(path).all() or path.min() < 0
            or path[:, :6].max() > POINT_TARGET or path[:, 6].max() > 30):
        raise ValueError("Expected bounded tendon knots and durations")
    prev = np.rint(initial / STEP)
    values = [prev[None]]
    ends = []
    elapsed = 0
    for row in path:
        target = np.rint(row[:6] / STEP)
        n = max(1, round(row[6] * RATE), int(np.ceil(abs(target - prev).max() / SLEW)))
        values.append(np.rint(np.linspace(prev, target, n + 1)[1:]))
        elapsed += n * SUB
        ends.append(elapsed)
        prev = target
    kgf = np.vstack(values) * STEP
    part = np.arange(1, SUB+1)[None, :, None] / SUB
    return (kgf[:-1, None] + np.diff(kgf, axis=0)[:, None] * part).reshape(-1, 6), ends


def pack(**fields):
    buf = BytesIO()
    np.savez_compressed(buf, **fields)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def unpack(blob):
    with np.load(BytesIO(base64.b64decode(blob)), allow_pickle=False) as data:
        return dict(data)


def batch(arm, paths, initial, full):
    cmds = [controls(path, initial) for path in paths]
    runs = arm.predict_many([kgf * NEWTONS_PER_KGF for kgf, _ in cmds])
    output = []
    for (kgf, ends), (p, n) in zip(cmds, runs, strict=True):
        hits = arm.surface(p)
        sim = observe(arm.target, p, n, hits)
        step = 1 if full else HZ // 10
        ids = np.unique(np.r_[np.arange(step-1, len(p), step), np.array(ends)-1])
        fields = dict(ticks=ids+1, ends=ends, xyz=p[ids, :, :3]*1000,
                      turn=sim["turn_deg"], links=sim["active"].sum(1).astype("u1"),
                      gap=sim["gap_mm"].min(1), sep=sim["separation_mm"])
        if len(p) >= HZ:
            g = goals.measure(arm.target, dict(sim, poses=p), goals.Goal(1, 0, 90), HZ)
            if g["angle_deg"] is not None:
                fields["grasp"] = [g["axial_mm"], g["angle_deg"]]
        if full:
            fields.update(poses=p, normal=n, kgf=kgf, active=sim["active"])
        output.append(pack(**fields))
    return output


def run(cfg, geom, paths, backward=None, full=False):
    start = perf_counter()
    arm = Arm(scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
    if backward is None:
        initial = REST
        p, _ = arm.advance(np.tile(REST * NEWTONS_PER_KGF, (HZ, 1)))
    else:
        arm = seeded(arm, np.asarray(backward["q"]))
        force = np.asarray(backward["force_n"])
        initial = force / NEWTONS_PER_KGF
        p, _ = arm.advance(np.tile(force, (8*HZ, 1)))
    state = pack(**{f"field{i}": x for i, x in enumerate(arm.state)})
    helper = goals.batch_helper.get()
    if helper and len(paths) >= 24:
        split = len(paths) - len(paths)//3
        future = helper.pool.submit(batch, arm, paths[split:], initial, full)
        traces = batch(arm, paths[:split], initial, full) + future.result()
        helper.completed += 1
    else:
        traces = batch(arm, paths, initial, full)
    return dict(traces=traces, seconds=perf_counter()-start, state=state,
                start_pose=p[-1].tolist(), device=arm.device)
