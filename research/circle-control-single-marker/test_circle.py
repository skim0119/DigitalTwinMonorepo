import struct
from types import SimpleNamespace as NS

import numpy as np

from circle import CircleProgress, TipTracker, check_loads, parse_args, reference


def test_single_marker_and_circle():
    fields = [NS(name=k, datatype=7, count=1, offset=4*i) for i, k in enumerate("xyz")]
    def cloud(points):
        data = b"".join(struct.pack("<fff", *p) for p in points)
        return NS(width=len(points), height=1, fields=fields, is_bigendian=False,
                  row_step=len(data), point_step=12, data=data)

    def marker(msg):
        return TipTracker().update(msg, 0)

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
    tracker = TipTracker()
    tracker.update(cloud(points), 0)
    moved = (.102, -.2, -.3)
    filtered = tracker.update(cloud([moved, moved, (0., 0., -.5)]), 50_000_000)
    assert 100 < filtered[0] < 102
    predicted = tracker.update(cloud(arm), 100_000_000)
    assert predicted[0] > filtered[0] and tracker.measured_stamp == 50_000_000
    tracker.update(cloud([moved]), 150_000_000)
    assert tracker.measured_stamp == 150_000_000
    assert tracker.update(cloud([moved]), 510_000_000) is None
    np.testing.assert_allclose(reference(20, 50, 20), [0, 50], atol=1e-12)
    np.testing.assert_allclose(reference(55, 50, 20), [50, 0], atol=1e-12)
    np.testing.assert_allclose(reference(0), [0, 0])
    np.testing.assert_allclose(reference(25), [0, 35], atol=1e-12)
    np.testing.assert_allclose(reference(95), [35, 0], atol=1e-12)


def test_measured_circle_progress():
    control = CircleProgress(100., 3.)
    for _ in range(100):
        np.testing.assert_allclose(control.update(np.array([30., 0.]), .1), [100., 0.])
    assert control.last_angle is None
    xy = np.array([100., 0.])
    for _ in range(200):
        xy = control.update(xy, .05)
        assert abs(np.linalg.norm(xy) - 100.) < 1e-8
        if control.laps == 2:
            break
    assert control.laps == 2
    stuck = CircleProgress(50., 20.)
    for _ in range(1000):
        stuck.update(np.array([50., 0.]), .1)
    assert stuck.laps == 0 and stuck.phase <= np.pi / 12 + 1e-9


def test_load_stop():
    records = []
    check_loads([0.1] * 6, 2., 1., records.append)
    try:
        check_loads([0., -2., 2.13, float("nan"), .1, .2], 2., 1., records.append)
    except RuntimeError as error:
        assert "motor 1: -2.0 kgf, motor 2: 2.13 kgf, motor 3: nan kgf" in str(error)
        assert records[0]["load_kgf"] == [0., -2., 2.13, None, .1, .2]
    else:
        raise AssertionError("Expected a tendon load stop")


if __name__ == "__main__":
    base = ["--data", "trials", "--radius-mm", "50"]
    speed = parse_args(base + ["--speed-mm-s", str(5 * np.pi)])
    period = parse_args(base + ["--period-s", "20"])
    np.testing.assert_allclose(speed.period_s, period.period_s)
    assert parse_args(base).period_s == 40
    test_measured_circle_progress()
    test_load_stop()
    test_single_marker_and_circle()
