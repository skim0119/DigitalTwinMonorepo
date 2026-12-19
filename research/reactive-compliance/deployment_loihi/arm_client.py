"""100 Hz simulated-arm client. No hardware access unless explicitly selected."""

import argparse
import ctypes as ct
from contextlib import contextmanager
import numpy as np
from client_session import ROOT, connect, directory, stream

CENTERS = {
    "distal": [65.53766968917336, -0.08225837894966745, 218.09788374445273],
    "middle": [20.278177529214677, -0.025329973767207282, 155.28796816966084],
    "clear": None,
}
NETWORK = "spirob_sensory_ei"
N = 600


class Arm:
    def __init__(self):
        lib = self.lib = ct.CDLL(str(ROOT / "build/plant.so"))
        ptr = ct.c_void_p
        lib.create_arm.argtypes = [ptr]
        lib.create_arm.restype = ptr
        lib.drop_arm.argtypes = [ptr]
        lib.drop_arm.restype = None
        lib.advance.argtypes = [ptr, ct.c_int, ct.c_int, ptr, ptr, ptr, ptr]
        lib.advance.restype = None
        geom = np.ascontiguousarray(
            np.loadtxt(
                ROOT.parents[2] / "numeric-rigidlink/assets/taper_arm_geometry_joint.csv",
                delimiter=",",
                skiprows=2,
                usecols=(1, 2, 3),
            )
        )
        if geom.shape != (20, 3):
            raise ValueError("Invalid geometry")
        self.p = lib.create_arm(geom.ctypes.data)
        self.zero = np.zeros(6)
        for k in range(-N, 0):
            self.step(k, 0, self.zero, None)

    def step(self, k, mode, error, center, result=None):
        if not -N <= k < N:
            raise ValueError("Invalid tick")
        err = np.ascontiguousarray(error, dtype=np.float64)
        if err.shape != (6,) or not np.isfinite(err).all():
            raise ValueError("Invalid input")
        cmd = np.zeros(7)
        if result is not None:
            if result.source_sequence != k:
                raise RuntimeError("Unexpected pipeline delay")
            cmd[:6] = result.output
            cmd[6] = result.payout_mm
            if not np.isfinite(cmd).all() or max(abs(cmd[:6])) > 28 or abs(cmd[6]) > 12:
                raise ValueError("Command outside simulated controller envelope")
            mode = -1
        ball = None if center is None else np.ascontiguousarray(center, dtype=float)
        if ball is not None and ball.shape != (3,):
            raise ValueError("Invalid center")
        out = np.empty(10)
        self.lib.advance(
            self.p,
            k,
            mode,
            err.ctypes.data,
            cmd.ctypes.data,
            None if ball is None else ball.ctypes.data,
            out.ctypes.data,
        )
        if not np.isfinite(out).all():
            raise ArithmeticError("Plant diverged")
        return np.r_[out, cmd]


@contextmanager
def plant():
    arm = Arm()
    try:
        yield arm
    finally:
        arm.lib.drop_arm(arm.p)


def simulate(case, driver, folder, brain=None, pace=True):
    center = CENTERS[case]
    with plant() as arm:
        free = np.array([arm.step(i, 0, arm.zero, None) for i in range(N)])
    noise = np.random.default_rng(29134).normal(0, 0.04, (N, 6))
    data = np.empty_like(free)
    errors = np.zeros((N, 6))

    def request(i):
        if i >= 2:
            errors[i] = data[i - 2, :6] - free[i - 2, :6] + noise[i - 2]
        return errors[i]

    with plant() as arm:

        def apply(i, result):
            data[i] = arm.step(
                i, 23, errors[i], center, result if driver == "closed" else None
            )

        if driver in ("closed", "shadow"):
            stream(
                brain,
                NETWORK if driver == "closed" else "recurrent_lif",
                N,
                request,
                apply,
                folder,
                pace,
            )
        else:
            for i in range(N):
                data[i] = arm.step(
                    i,
                    {"passive": 0, "smooth": 10, "fast": 23}[driver],
                    request(i),
                    center,
                )
    np.savez_compressed(
        folder / (case + "-" + driver + ".npz"),
        tension_N=data[:, :6],
        peak_N=data[:, 6],
        tip_mm=data[:, 7:10],
        shortening_mm=data[:, 10:16],
        payout_mm=data[:, 16],
        input_N=errors,
        free=free,
    )
    print(
        case,
        driver,
        "peak N",
        round(data[:, 6].max(), 4),
        "max payout mm",
        round(abs(data[:, 16]).max(), 4),
    )
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=list(CENTERS), default="middle")
    parser.add_argument(
        "--driver", choices=["local", "shadow", "closed"], default="local"
    )
    args = parser.parse_args()
    dest = directory()
    for mode in ["passive", "smooth", "fast"]:
        simulate(args.case, mode, dest)
    if args.driver != "local":
        simulate(args.case, args.driver, dest, connect())
