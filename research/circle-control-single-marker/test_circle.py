import struct
from types import SimpleNamespace as NS

import numpy as np

from circle import marker, reference


def test_single_marker_and_circle():
    fields = [NS(name=k, datatype=7, count=1, offset=4*i) for i, k in enumerate("xyz")]
    def cloud(points):
        data = b"".join(struct.pack("<fff", *p) for p in points)
        return NS(width=len(points), height=1, fields=fields, is_bigendian=False,
                  row_step=len(data), point_step=12, data=data)

    arm = [(i, 0., z) for i, z in enumerate([.5]*5 + [.3]*4 + [.1]*4)]
    tip = (.1, -.2, -.3)
    points = arm[:5] + [tip] + arm[5:]
    for ordered in (points, points[::-1]):
        np.testing.assert_allclose(marker(cloud(ordered)), [100, -200, -300])
    np.testing.assert_allclose(marker(cloud(points + points)), [100, -200, -300])
    assert marker(cloud(points + [(0, 0, .7)])) is None
    assert marker(cloud(arm)) is None
    assert marker(cloud(arm + [(0, 0, float("nan"))])) is None
    assert marker(cloud(arm[:-1] + [tip, (0, 0, tip[2])])) is None
    np.testing.assert_allclose(reference(0), [0, 0])
    np.testing.assert_allclose(reference(25), [0, 35], atol=1e-12)
    np.testing.assert_allclose(reference(95), [35, 0], atol=1e-12)


if __name__ == "__main__":
    test_single_marker_and_circle()
