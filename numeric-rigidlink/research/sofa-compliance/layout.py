import numpy as np

g = np.loadtxt(
    "../../assets/taper_arm_geometry_joint.csv",
    delimiter=",",
    skiprows=2,
    usecols=(1, 2, 3),
)
z = np.r_[0, g[:, 0]]
r = np.r_[g[0, 2], g[:, 2]] / 2


def position(d, x, job):
    balls = d["balls"].copy()
    if job == "relative":
        pt = np.array([np.interp(d["s"] * z[-1], z, v) for v in x[300].T])
        pt[:2] += d["offset"] * pt[:2] / np.linalg.norm(pt[:2])
        balls[:, :3] += pt - d["center"]
    return balls


def gap(x, balls):
    grid = np.linspace(0, z[-1], 101)
    pts = np.array([np.interp(u, z, x[:, j]) for u in grid for j in range(3)]).reshape(
        -1, 3
    )
    return (
        np.linalg.norm(pts[:, None, :] - balls[None, :, :3], axis=-1)
        - np.interp(grid, z, r)[:, None]
        - balls[:, 3]
    ).min()


if __name__ == "__main__":
    for i in range(6):
        d = np.load(f"build/rigid{i}.npz")
        x = np.load("build/free12_1_%d.npz" % (2 if i == 2 else 0))["x"]
        for job in ("fixed", "relative"):
            print(i, job, gap(x[-1], position(d, x, job)))
