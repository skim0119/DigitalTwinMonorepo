"""Gauge-feedback circle experiments. Run from this directory after make build/arm.so."""

from functools import lru_cache
import ctypes as ct
import numpy as np

geom = np.loadtxt(
    "../../assets/taper_arm_geometry_joint.csv",
    delimiter=",",
    skiprows=2,
    usecols=(1, 2, 3),
)
lengths = np.r_[0.0, geom[:, 0]]
radii = np.r_[geom[0, 2], geom[:, 2]] / 2
dll = ct.CDLL("./build/arm.so")
dll.simulate.argtypes = [ct.c_void_p] * 9
dll.simulate.restype = None


def sim(
    cal=None,
    noise=None,
    period=6.0,
    amp=13.0,
    bias=2.0,
    kt=2.0,
    tau=0.08,
    E=1.0,
    kc=5.0,
    drag=0.0,
    sub=4,
    mode=0,
    delay=0,
    gain=1.2,
    threshold=0.08,
    hold=0.25,
    speed=60.0,
    direction=0.5,
    center=(0.0, 0.0, 0.0),
    R=0.0,
    phase=0.0,
    lead=0.6,
    mu=0.0,
    alpha=0.1,
    trace=None,
    account=None,
    recurrent=True,
    rhythm=None,
    spiking=False,
    poles=4,
    events=None,
):
    # Guard buffer sizes at the native boundary, even in optimized Python.
    T = int(np.floor(100 * period + 0.5))
    if (
        T < 50
        or not isinstance(sub, int)
        or sub < 1
        or not isinstance(delay, int)
        or delay < 0
        or not (0 <= direction <= 0.5)
        or min(kt, kc, tau, hold, E) <= 0
        or abs(period - T / 100) > 1e-10
    ):
        raise ValueError("Invalid integration, delay, or material parameters")
    if geom.shape != (20, 3) or not geom.flags.c_contiguous:
        raise ValueError("Expected 20 geometry rows")
    out = np.empty((T, 80))
    if cal is not None:
        if not (
            cal.shape == out.shape
            and cal.flags.c_contiguous
            and cal.dtype == np.float64
        ):
            raise ValueError("Expected T x 80 float64 calibration")
        if noise is None:
            noise = np.zeros((T, 6))
        if not (
            noise.shape == (T, 6)
            and noise.flags.c_contiguous
            and noise.dtype == np.float64
        ):
            raise ValueError("Expected T x 6 float64 sensor noise")
    par = np.array(
        [
            period,
            amp,
            bias,
            kt,
            tau,
            E,
            kc,
            drag,
            sub,
            mode,
            delay,
            gain,
            threshold,
            hold,
            speed,
            direction,
            *center,
            R,
            phase,
            lead,
            mu,
            alpha,
            recurrent,
            poles if spiking else 0,
        ],
        float,
    )
    if par.shape != (26,) or not np.isfinite(par).all():
        raise ValueError("Malformed simulator arguments")
    if trace is not None:
        if (
            trace.shape != (T, 64)
            or trace.dtype != np.float64
            or not trace.flags.c_contiguous
            or not trace.flags.writeable
        ):
            raise ValueError("Expected writable T x 64 trace")
        trace.fill(0)
    if account is not None and (
        account.shape != (T, 4)
        or account.dtype != np.float64
        or not account.flags.c_contiguous
        or not account.flags.writeable
    ):
        raise ValueError("Expected writable T x 4 work and contact records")
    if rhythm is not None and (
        rhythm.shape != (T, 8)
        or rhythm.dtype != np.float64
        or not rhythm.flags.c_contiguous
        or not rhythm.flags.writeable
    ):
        raise ValueError("Expected writable T x 8 oscillator records")
    if poles not in (3, 4):
        raise ValueError("Expected three or four readout poles")
    if spiking and (not recurrent or period != 6 or sub != 4):
        raise ValueError("The LIF ring is calibrated for 400 Hz and a six-second cycle")
    if events is not None and (
        not spiking
        or events.shape != (2400, 120)
        or events.dtype != np.uint8
        or not events.flags.c_contiguous
        or not events.flags.writeable
    ):
        raise ValueError("Expected a writable 2400 x 120 uint8 LIF raster")
    dll.simulate(
        geom.ctypes.data,
        par.ctypes.data,
        None if cal is None else cal.ctypes.data,
        None if noise is None else noise.ctypes.data,
        out.ctypes.data,
        None if trace is None else trace.ctypes.data,
        None if account is None else account.ctypes.data,
        None if rhythm is None else rhythm.ctypes.data,
        None if events is None else events.ctypes.data,
    )
    return out


@lru_cache(maxsize=100)
def free(**kw):
    return sim(**kw)


def sphere(cal, s, offset):
    x = cal[len(cal) // 2, 6:69].reshape(-1, 3)
    pt = np.array([np.interp(s * lengths[-1], lengths, a) for a in x.T])
    pt[:2] += offset * pt[:2] / np.linalg.norm(pt[:2])
    return pt


def metrics(z, cal):
    tip = z[:, 66:69]
    err = np.linalg.norm(tip - cal[:, 66:69], axis=1)
    phi = np.unwrap(np.arctan2(tip[:, 1], tip[:, 0]))
    turns = (phi[-1] - phi[0]) / (2 * np.pi)
    speed = np.linalg.norm(np.diff(tip, axis=0), axis=1) * 100
    rmin = np.linalg.norm(tip[:, :2], axis=1).min()
    hit = np.flatnonzero(z[:, 73] > 0)
    evt = np.flatnonzero(z[:, 77] != 0)
    lag = np.unwrap(np.arctan2(cal[:, 67], cal[:, 66])) - phi
    lag -= round(lag[0] / (2 * np.pi)) * 2 * np.pi
    recovered = err[-50:].max() < 5 and not np.any(z[-50:, 73] > 0)
    passed = turns > 0.95 and rmin > 10 and recovered
    return dict(
        peak=z[:, 73].max(),
        impulse=z[:, 74].sum(),
        rms=np.mean(err**2) ** 0.5,
        end=err[-50:].max(),
        turns=turns,
        speed=speed.max(),
        tv=np.linalg.norm(np.diff(tip, n=2, axis=0), axis=1).sum() * 100,
        payout_tv=np.abs(np.diff(z[:, 75])).sum(),
        update=np.sum(abs(np.diff(z[:, 75])) > 0.001),
        gap=z[:, 72].min(),
        start=z[0, 72],
        release=abs(z[:, 75]).max(),
        spikes=abs(z[:, 77]).sum(),
        tension=z[:, 78].max(),
        rmin=rmin,
        lag=lag.max(),
        passed=int(passed),
        active=len(evt),
        first=int(evt[0]) if len(evt) else -1,
        onset=int(hit[0]) if len(hit) else -1,
        duration=0.01 * len(hit),
        slack=np.mean(z[:, :6] == 0),
        neg=np.sum(z[:, 77] < 0),
    )
