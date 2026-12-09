import struct
from types import SimpleNamespace as NS

import numpy as np

from circle import marker, reference


def test_single_marker_and_circle():
    fields = [NS(name=k, datatype=7, count=1, offset=4*i) for i, k in enumerate("xyz")]
    msg = NS(width=1, height=1, fields=fields, is_bigendian=False, row_step=12, point_step=12,
             data=struct.pack("<fff", .1, -.2, .3))
    np.testing.assert_allclose(marker(msg), [100, -200, 300])
    msg.width = 2
    assert marker(msg) is None
    msg.width = 1
    msg.data = struct.pack("<fff", float("nan"), 0, 0)
    assert marker(msg) is None
    np.testing.assert_allclose(reference(0), [0, 0])
    np.testing.assert_allclose(reference(25), [0, 35], atol=1e-12)
    np.testing.assert_allclose(reference(95), [35, 0], atol=1e-12)


if __name__ == "__main__":
    test_single_marker_and_circle()
