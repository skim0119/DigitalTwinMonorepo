"""Recover deformed meridians and first projected collision of the tapered arm."""

import numpy as np
from shapely.geometry import Polygon
from shapely.validation import explain_validity
from bend_transient import axial, L, pivot, centers, half, guide
from tapered_mesh import OUT


def positions(X, q, modes):
    r, z = X.T
    A = np.r_[0, L @ q]
    origins = np.r_[0, centers]
    pos = axial(q, origins)
    j = np.searchsorted(origins, z, side="right").clip(1, len(centers))
    h = np.r_[0, half]
    left, right = origins[j - 1] + h[j - 1], origins[j] - h[j]
    fraction = np.clip((z - left) / (right - left), 0, 1)
    # Corotate each linear displacement about its two bounding drum stations.
    # The rigid first-order part is removed before applying the finite rotation.
    U, V, _ = modes
    axis = np.maximum(origins[:, None] - pivot, 0) @ q

    def transform(i):
        co, si = np.cos(A[i]), np.sin(A[i])
        y = r[None, :] * np.array([[-1], [1]])
        dy = U - axis[i] - (z - origins[i]) * A[i]
        dx = np.array([[-1], [1]]) * V + y * A[i]
        return np.stack(
            [
                pos[i, 0] + co * (z - origins[i] + dx) - si * (y + dy),
                pos[i, 1] + si * (z - origins[i] + dx) + co * (y + dy),
            ],
            axis=-1,
        )

    return (
        transform(j - 1) * (1 - fraction[None, :, None])
        + transform(j) * fraction[None, :, None]
    )


def cables(q):
    a = L @ q
    orient = np.c_[np.cos(a), np.sin(a)]
    perp = np.c_[-np.sin(a), np.cos(a)]
    base = axial(q, centers)
    for side in (-1, 1):
        out = [np.array([0, side * guide(0)[0]])]
        for i in range(len(q)):
            for s in (-1, 1):
                out.append(
                    base[i]
                    + s * half[i] * orient[i]
                    + side * guide(centers[i] + s * half[i])[0] * perp[i]
                )
        yield np.array(out)


def check():
    b = np.load(OUT / "bend-0.4.npz")
    X, T, shape, loop = [b[k] for k in ["X", "T", "shape", "loop"]]
    for i, q in enumerate(b["q"]):
        xy = positions(X, q, shape @ q)
        sections = [Polygon(side[loop]) for side in xy]
        for a in sections:
            assert a.is_valid, (i, explain_validity(a))
        assert sections[0].intersection(sections[1]).area < 1e-8
        if i % 15 == 0:
            print(i, np.round(xy.min((0, 1)), 1), np.round(xy.max((0, 1)), 1))


if __name__ == "__main__":
    check()
