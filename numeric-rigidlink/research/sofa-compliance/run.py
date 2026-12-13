import ctypes as ct
import sys
import numpy as np
from fem import Arm, Sofa

lib = ct.CDLL("./build/control.so")
ptr = ct.c_void_p
lib.init_loop.argtypes = [ct.c_double]
lib.init_loop.restype = ptr
lib.control.argtypes = [ptr, ct.c_int, ct.c_int, ptr, ptr]
lib.control.restype = None
lib.destroy_loop.argtypes = [ptr]
lib.destroy_loop.restype = None


def simulate(d, m, balls, n=12, sub=1, template=None, model=Arm):
    mode = {"passive": 0, "ei": 10, "fast": 23}[m]
    arm = model(n, 0.0025 / sub, balls)
    state = lib.init_loop(float(d["phase"]))
    cmd = np.empty(7)
    samples = np.empty((2400, 2))
    x = np.empty((600, 21, 3))
    g = np.empty((600, 6))
    err = np.zeros(6)
    for k in range(-2400, 2400):
        if k == 0:
            arm.obj.position.value = balls[:, :3].tolist()
        if mode and k >= 8 and k % 4 == 0:
            j = k // 4 - 2
            err = g[j] - template[j] + d["noise"][j]
        lib.control(state, k, mode, err.ctypes.data, cmd.ctypes.data)
        force = 0
        for _ in range(sub):
            nodes, f, load = arm.step(cmd[:6])
            force += load / sub
        if k >= 0:
            samples[k] = force, cmd[6]
            if k % 4 == 3:
                x[k // 4] = nodes
                g[k // 4] = f
    lib.destroy_loop(state)
    Sofa.Simulation.unload(arm.root)
    assert np.isfinite(x).all()
    return x, g, samples


if __name__ == "__main__":
    job = sys.argv[1]
    i = int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    sub = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    d = dict(np.load(f"build/rigid{i}.npz"))
    key = f"{n}_{sub}_{2 if i == 2 else 0}"
    if job == "free":
        x, g, samples = simulate(
            d, "passive", np.array([[0.0, 0.0, 1000.0, 14.0]]), n, sub
        )
        print(
            "radius",
            np.percentile(np.linalg.norm(x[:, -1, :2], axis=1), [0, 50, 100]),
            flush=True,
        )
        np.savez_compressed(f"build/free{key}.npz", x=x, g=g)
    else:
        free = np.load(f"build/free{key}.npz")
        from layout import gap, position

        balls = position(d, free["x"], job)
        assert gap(free["x"][-1], balls) > 0
        m = sys.argv[5]
        x, g, samples = simulate(d, m, balls, n, sub, free["g"])
        print(
            job,
            i,
            m,
            samples[:, 0].max(),
            samples[:, 0].sum() / 400,
            np.max(abs(samples[:, 1])),
            flush=True,
        )
        np.savez_compressed(
            f"build/all_{job}{i}_{n}_{sub}_{m}.npz",
            x=x,
            g=g,
            samples=samples,
            balls=balls,
        )
