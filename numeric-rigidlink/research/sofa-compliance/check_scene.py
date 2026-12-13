"""Repeat the hardest compound encounter and check all tetrahedral volumes."""

import numpy as np
from fem import mesh, Arm
from run import simulate

d = dict(np.load("build/rigid3.npz"))
saved = np.load("build/all_relative3_12_1_fast.npz")
pts, tets = mesh(12)


def determinant(nodes):
    p = nodes[tets]
    return np.linalg.det(p[:, 1:] - p[:, :1])


initial = determinant(pts)
assert initial.min() > 0


class CheckedArm(Arm):
    minimum = 1.0

    def step(self, cmd):
        row = super().step(cmd)
        ratio = determinant(self.dofs.position.array()) / initial
        assert ratio.min() > 0
        CheckedArm.minimum = min(CheckedArm.minimum, ratio.min())
        return row


x, g, s = simulate(
    d,
    "fast",
    saved["balls"],
    template=np.load("build/free12_1_0.npz")["g"],
    model=CheckedArm,
)
for arr, key in [(x, "x"), (g, "g"), (s, "samples")]:
    np.testing.assert_allclose(arr, saved[key], atol=1e-7)
print("Minimum signed volume ratio", CheckedArm.minimum)
