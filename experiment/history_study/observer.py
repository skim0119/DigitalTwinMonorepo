"""Shooting observer for the 19-joint Case 13 dynamics. No hardware interface."""

import ctypes as ct
import tempfile
import subprocess
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import sys

model_dir = Path(__file__).resolve().parents[2] / "numeric-rigidlink"
sys.path[:0] = [str(model_dir / "research" / "neural_material"), str(model_dir)]
import engine  # noqa: E402


@lru_cache(None)
def lib():
    # Copy the complete mechanical state across lap boundaries. Only the reference
    # rotation gets an innovation. Current geometry and Maxwell states stay fixed.
    code = Path(engine.__file__).with_name("material.cpp").read_text()

    def sub(k, v):
        nonlocal code
        assert code.count(k) == 1
        code = code.replace(k, v)

    sub(
        "Pose *trace) {",
        """Pose *trace, double *state, const V *corr, int resume, int flow_on,
            double *peak_ratio, double *flow_delta, double *ref_out) {
        static_assert(sizeof(Joint)==27*sizeof(double));""",
    )
    sub(
        "auto kin = [&]() {",
        """if(resume) memcpy(a,state,sizeof(a));
        for(int i=0;i<N;i++){
            if(corr[i].norm()>0){
                a[i].ref=(a[i].ref*expq(corr[i])).unit();
                a[i].strain=(a[i].ref.inv()*a[i].q).logq();
            }
        }
        auto kin = [&]() {""",
    )
    sub(
        "if (step > 0 || tz != 0) {",
        """*peak_ratio=max(*peak_ratio,rad/(y*(1-c.spread)));
        if (flow_on && (step > 0 || tz != 0)) {
          flow_delta[i]+=step;""",
    )
    sub(
        "out[k] = sqrt(sums[k] / w[k]) * (k % 2 ? 180. / 3.141592653589793 : 1.);",
        """out[k] = sqrt(sums[k] / w[k]) * (k % 2 ? 180. / 3.141592653589793 : 1.);
        memcpy(state,a,sizeof(a));
        for(int i=0;i<N;i++){
            V d=(r.init[i].inv()*a[i].ref).logq();
            ref_out[2*i]=d.x; ref_out[2*i+1]=d.y;
        }""",
    )
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "carry.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-x",
                "c++",
                "-",
                "-o",
                str(target),
            ],
            input=code,
            text=True,
            check=True,
        )
        dll = ct.CDLL(str(target))
        dll.run.argtypes = (
            engine.lib.run.argtypes
            + [ct.c_void_p] * 2
            + [ct.c_int] * 2
            + [ct.c_void_p] * 3
        )
        dll.run.restype = None
        return dll


def basis(c):
    # Two linear modes per bending axis, coefficients in degrees per joint.
    b = np.zeros((19, 3))
    b[:, :2] = np.c_[np.ones(19), np.linspace(-1, 1, 19)] @ np.asarray(c).reshape(2, 2)
    return np.deg2rad(b)


def predict(x0, rows, state=None, c=None, flow=True):
    x0 = np.ascontiguousarray(x0, float)
    rows = np.ascontiguousarray(rows, float)
    assert x0.shape == (92,) and rows.shape[1:] == (25,) and len(rows) > 0
    assert np.all(np.isfinite(rows)) and np.all(np.diff(rows[:, 0]) >= 0)
    assert np.all(np.isfinite(x0)) and np.all(np.isin(x0[-2:], np.arange(20)))
    assert state is None or (state.shape == (19, 27) and state.dtype == np.float64)
    carry = np.zeros((19, 27)) if state is None else state.copy()
    corr = basis(np.zeros(4) if c is None else c)
    theta = np.zeros(33)
    err = np.empty(4)
    trace = np.empty((len(rows), 2, 7))
    peak = np.zeros(1)
    integral = np.zeros(19)
    ref = np.empty((19, 2))

    def p(x):
        return x.ctypes.data

    lib().run(
        p(engine.MODEL),
        p(x0),
        p(rows),
        len(rows),
        p(engine.SETTINGS),
        p(theta),
        0,
        240.0,
        p(err),
        p(trace),
        p(carry),
        p(corr),
        int(state is not None),
        int(flow),
        p(peak),
        p(integral),
        p(ref),
    )
    assert np.isfinite(trace).all() and np.isfinite(carry).all()
    return SimpleNamespace(
        state=carry,
        position=trace[:, :, :3],
        trace=trace,
        ratio=peak.item(),
        flow_deg=np.rad2deg(integral),
        reference_deg=np.rad2deg(ref),
    )


def verify(x0, rows):
    trial = engine.Trial.__new__(engine.Trial)
    trial.init = np.ascontiguousarray(x0, float)
    trial.rows = np.ascontiguousarray(rows, float)
    original = trial.rollout("frozen", np.zeros(33))[1]
    k = len(rows) // 2
    a = predict(x0, rows[: k + 1])
    b = predict(x0, rows[k:], a.state)
    both = np.concatenate([a.trace[1:], b.trace[1:]])
    np.testing.assert_allclose(original, both, rtol=1e-9, atol=1e-7)
    return np.max(np.abs(original - both))


def correct(x0, rows, state, obs, weight, flow=True, steps=2):
    """Fit the state at the beginning of the completed block, propagate to its end."""
    mask = weight > 0
    assert mask.any() and np.isfinite(obs[mask]).all()
    weight = weight.copy()
    for j in range(2):
        weight[:, j] /= max(1.0e-20, weight[:, j].sum())
    W = np.sqrt(weight[mask])[:, None]
    # 4 mm position scale versus 0.55 degree mode prior.
    regularizer = (4.0 / 0.55) ** 2

    def residual(c):
        r = predict(x0, rows, state, c, flow)
        return r, ((r.position[mask] - obs[mask]) * W).ravel()

    c = np.zeros(4)
    r, e = residual(c)
    for _ in range(steps):
        h = 0.12

        def col(v):
            return (residual(c + v)[1] - residual(c - v)[1]) / (2 * h)

        J = np.stack([col(v) for v in h * np.eye(4)], axis=1)
        dc = np.linalg.solve(
            J.T @ J + regularizer * np.eye(4), -J.T @ e - regularizer * c
        )
        for gain in (1.0, 0.5, 0.25):
            q = np.clip(c + gain * dc, -1.25, 1.25)
            r1, e1 = residual(q)
            if e1 @ e1 + regularizer * q @ q < e @ e + regularizer * c @ c:
                c, r, e = q, r1, e1
                break
        else:
            break
    return r, c
