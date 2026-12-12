"""Frozen-contact diagnostic, evaluated offline. This file is never imported by the controller."""

import numpy as np
from experiments import placements, episode, write
from study import lengths, geom, radii

a = 0.74 * radii[1:-1]
K = np.pi / 4 * (radii[1:-1] ** 4 - (geom[:-1, 1] / 2) ** 4) / np.diff(lengths)[:-1]
S = np.sum(a * a / K)
B = np.kron(a[None, :], np.eye(2))


def coordinates(nodes):
    # Decompose successive tangent changes into Ry(q_x) Rx(-q_y).
    triad = np.eye(3)
    q = []
    for j in range(1, 20):
        t = triad.T @ (nodes[j + 1] - nodes[j]) / np.diff(lengths)[j]
        u, v = np.arctan2(t[0], t[2]), np.arcsin(np.clip(t[1], -1, 1))
        q.extend([u, v])
        triad = rotate(triad, u, v)
    return np.array(q)


def rotate(triad, u, v):
    x, y, z = triad.T
    c = z * np.cos(u) + x * np.sin(u)
    return np.column_stack(
        (
            x * np.cos(u) - z * np.sin(u),
            y * np.cos(v) - c * np.sin(v),
            c * np.cos(v) + y * np.sin(v),
        )
    )


def forward(q):
    triad = np.eye(3)
    nodes = [np.zeros(3), np.array([0, 0, lengths[1]])]
    axes = []
    for j, (u, v) in enumerate(q.reshape(19, 2)):
        axes.append(triad[:, 1])
        triad = rotate(triad, u, v)
        axes.append(-triad[:, 0])
        nodes.append(nodes[-1] + triad[:, 2] * (lengths[j + 2] - lengths[j + 1]))
    return np.array(nodes), np.array(axes)


def gradient(nodes, center):
    q = coordinates(nodes)
    x, w = forward(q)
    assert np.max(abs(nodes - x)) < 1e-7
    L = np.diff(lengths)
    u = np.diff(x, axis=0) / L[:, None]
    p = np.sum((center - x[:-1]) * u, axis=1)
    slope = np.diff(radii) / L
    s = np.clip(
        p
        + slope
        * np.linalg.norm(center - x[:-1] - u * p[:, None], axis=1)
        / np.sqrt(1 - slope * slope),
        0,
        L,
    )
    diff = x[:-1] + s[:, None] * u - center
    dist = np.linalg.norm(diff, axis=1)
    j = np.argmin(dist - radii[:-1] - s * slope)
    n = diff[j] / dist[j]
    g = np.zeros(38)
    g[: 2 * j] = (
        np.cross(w[: 2 * j], center + diff[j] - np.repeat(x[1 : 1 + j], 2, axis=0)) @ n
    )
    return g, q


def diagnostic(c):
    (_, z, _, center), (_, r, _, _) = episode(c, methods=["passive", "lif"])
    peak = z[:, 73].argmax()
    events = np.flatnonzero(r[:, 77])
    i = events[0] if len(events) else peak
    result = {"id": c["id"]}
    for tag, t in [("peak", peak), ("trigger", i)]:
        g, q = gradient(z[t, 6:69].reshape(21, 3), center)
        phi = c["phase"] + 2 * np.pi * ((t + 0.75) / 600 - 0.5)
        h = B @ (g / np.repeat(K, 2))
        unit = np.array([np.cos(phi), np.sin(phi)])
        result[tag + "_coupling"] = np.linalg.norm(h) * 2 / (1 + 6 * S)
        result[tag + "_radial"] = -h @ unit * 2 / (1 + 6 * S)
        result[tag + "_slack"] = int(min(z[t, :6]) == 0)
    result["first_sign"] = np.sign(r[i, 77])
    result["after_peak"] = int(i >= peak)
    return [result]


if __name__ == "__main__":
    write("diagnostic", placements(), diagnostic)
