"""Causal prefix fits and open-loop predictions for a changed input."""

from types import SimpleNamespace as NS
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from observer import engine, predict, correct
from recordings import start, interp, GRID
from rotations import rotation_exp

YAW = R.from_euler("z", 99.1986309311401, degrees=True)
INDEX = [10, 18]


def register(p, q, mount=None):
    """Three-knot bend fit. Learn mounts only on the pretrial baseline."""
    p0 = YAW.inv().apply(p[1:])
    a = engine.OverdampedSpiRob(**engine.PARAMS)
    arc = np.cumsum(a.length)[:-1]
    arc = arc / arc[-1]

    def residual(u):
        x, y = u.reshape(2, 3)
        a.rotation = rotation_exp(
            np.c_[
                np.interp(arc, [0, 0.5, 1], x), np.interp(arc, [0, 0.5, 1], y), arc * 0
            ]
        )
        a.update_kinematics()
        tips = a.ends[INDEX] * 1000
        if mount is not None:
            tips = tips + R.from_quat(a.orientation[INDEX]).apply(mount[:, :3])
        return np.r_[(tips - p0).ravel(), 5 * u]

    opt = least_squares(residual, np.zeros(6), bounds=(-0.35, 0.35))
    assert opt.success
    residual(opt.x)
    if mount is None:
        inv = R.from_quat(a.orientation[INDEX]).inv()
        mount = np.c_[
            inv.apply(p0 - a.ends[INDEX] * 1000),
            (inv * YAW.inv() * R.from_quat(q[1:])).as_quat(),
        ]
    return np.r_[a.rotation.ravel(), mount.ravel(), INDEX].astype(float)


def initial(d):
    k = np.flatnonzero(d.phase == "baseline")[-1]
    mask = d.pt <= d.t[k]
    p = np.median(d.p[mask][-250:], axis=0)
    q = np.array([R.from_quat(d.q[mask, j][-250:]).mean().as_quat() for j in range(3)])
    return k, register(p, q)


def rows(t, force):
    return np.ascontiguousarray(
        np.c_[t - t[0], force[:, [0, 2, 1, 3, 4, 5]] * 9.80665, np.ones((len(t), 18))],
        float,
    )


def measured(d, i, j):
    return rows(d.t[i : j + 1], d.load[i : j + 1])


def next_input(d, key, j):
    # The schedule was written before actuation. No realized command enters here.
    plan = [(dt, cmd) for name, dt, cmd in d.plan if name.startswith(key + "_")][4:]
    edge = np.r_[0, np.cumsum([dt for dt, _ in plan])]
    assert np.isclose(edge[-1], GRID[-1])
    u = interp(GRID, np.vstack([np.full(6, 0.1)] + [cmd for _, cmd in plan]), edge)
    load = u.copy()
    load[0] = d.load[j]
    for k, r in enumerate(np.exp(-np.diff(GRID) / 0.55)):
        load[k + 1] = r * load[k] + (1 - r) * u[k + 1]
    return load


def tip(r):
    return YAW.apply(r.position[:, 1])


def markers(d, i, j):
    # Attach only new frames received by the current sample.
    idx = d.pt.searchsorted(d.t[i : j + 1], side="right") - 1
    fresh = np.r_[False, np.diff(idx) > 0]
    obs = YAW.inv().apply(d.p[idx, 1:].reshape(-1, 3)).reshape(-1, 2, 3)
    w = np.repeat(fresh[:, None], 2, axis=1).astype(float)
    return obs, w


def forecast(d, requested=None):
    k, x0 = initial(d)
    state = {name: None for name in ("fixed", "observer", "no_flow")}
    for key, (i, j) in d.windows.items():
        assert i >= k
        s = start(d, j)
        load = next_input(d, key, j)
        future = rows(GRID, load)
        history = measured(d, i, j)
        obs, w = markers(d, i, j)
        tracks = {}
        stats = {}
        incoming = {}
        for name, prev in state.items():
            flow = name != "no_flow"
            gap = predict(x0, measured(d, k, i), prev, flow=flow)
            if name == "fixed":
                fit = predict(x0, history, gap.state)
                bias = YAW.apply(
                    (obs[:, 1] - fit.position[:, 1])[w[:, 1] > 0].mean(axis=0)
                )
            else:
                fit, c = correct(x0, history, gap.state, obs, w, flow=flow)
                if flow:
                    stats.update({f"mode{j}_deg": x for j, x in enumerate(c)})
            pred = predict(x0, future, fit.state, flow=flow)
            tracks[name] = tip(pred)
            state[name] = fit.state
            incoming[name] = fit.state.copy()
            stats[name + "_ratio"] = max(r.ratio for r in [gap, fit, pred])
            stats[name + "_flow_deg"] = sum(
                abs(r.flow_deg).sum() for r in [gap, fit, pred]
            )
        tracks["mean_bias"] = tracks["fixed"] + bias
        tracks["hold"] = np.tile(s.p[2], (len(GRID), 1))
        visible = register(s.p, s.q, x0[76:90].reshape(2, 7))
        relaxed = predict(visible, future)
        tracks["visible"] = tip(relaxed)
        stats["visible_ratio"] = relaxed.ratio
        # Sensitivity checks that explicitly remove the initial translation error.
        for name in ("visible", "observer", "fixed"):
            tracks[name + "_anchored"] = s.p[2] + (tracks[name] - tracks[name][0])
        yield NS(
            key=key,
            tracks=tracks,
            stats=stats,
            incoming=incoming,
            x0=x0,
            visible=visible,
            load=load,
        )
        if key == requested:
            break
        k = j
