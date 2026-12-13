"""Position-only NatNet input for progress_pi. Standalone mode never opens motors."""

from collections import Counter
import time
import numpy as np
from scipy.spatial.transform import Rotation


def select(points, base, previous=None):
    delta = np.asarray(points, float).reshape(-1, 3) - base
    region = (
        (np.linalg.norm(delta[:, :2], axis=1) < 120)
        & (delta[:, 2] < -205)
        & (delta[:, 2] > -300)
    )
    candidates = delta[region]
    if not len(candidates):
        return None
    # NatNet may report both labeled and unlabeled copies of one point.
    lowest = candidates[np.argmin(candidates[:, 2])]
    if np.any(np.linalg.norm(candidates - lowest, axis=1) > 2):
        return None
    tip = candidates.mean(axis=0)
    if previous is not None and np.linalg.norm(tip - previous) > 5:
        return None
    return tip


def stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


class SlipGate:
    """Confirm a short continuation of measured motion across a dropout (mm, ns)."""

    def __init__(self):
        self.pending = []

    def confirm(self, previous, anchor, stamp_ns, tip, t):
        dt = (t - stamp_ns) / 1e9
        displacement = tip - anchor
        distance = np.linalg.norm(displacement)
        speed_axis = anchor - previous
        length = np.linalg.norm(speed_axis)
        if not (
            0 < dt <= 0.12
            and 5 < distance <= min(20, 5 + 500 * dt)
            and length >= 0.5
            and displacement @ speed_axis >= 0.5 * distance * length
        ):
            self.pending.clear()
            return False
        if self.pending:
            last_t, last_tip = self.pending[-1]
            if not (
                0 < t - last_t <= 30_000_000 and np.linalg.norm(tip - last_tip) <= 5
            ):
                self.pending.clear()
                return False
        self.pending.append((t, tip))
        if len(self.pending) >= 5 and t - self.pending[0][0] >= 12_000_000:
            self.pending.clear()
            return True
        return False


class Marker:
    def __init__(self, *, allow_slip=False):
        self.slip = SlipGate() if allow_slip else None
        self.previous = None
        self.last_jump = None
        import rclpy
        from sensor_msgs.msg import PointCloud2
        from motion_capture_tracking_interfaces.msg import NamedPoseArray
        from rclpy.qos import QoSProfile, ReliabilityPolicy

        self.node = rclpy.create_node("spirob_single_marker")
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.base = self.xyz = self.quat = self.stamp = None
        self.since = self.last = self.base_time = None
        self.samples = 0
        self.stats = Counter()
        self.node.create_subscription(NamedPoseArray, "/poses", self.reference, q)
        self.node.create_subscription(
            PointCloud2, "/spirob_natnet/pointCloud", self.cloud, q
        )

    def reference(self, msg):
        self.base = None
        for body in msg.poses:
            if body.name == "arm_base":
                p, q = body.pose.position, body.pose.orientation
                pos = 1000 * np.array([p.x, p.y, p.z])
                quat = np.array([q.x, q.y, q.z, q.w])
                if np.isfinite(pos).all() and abs(np.linalg.norm(quat) - 1) < 0.01:
                    self.base, self.rotation = pos, quat
                    self.base_stamp = stamp(msg)
                    self.base_time = time.monotonic()
                    self.frame = msg.header.frame_id

    def cloud(self, msg):
        now = time.monotonic()
        self.stats["clouds"] += 1
        t = stamp(msg)
        if (
            self.base is None
            or now - self.base_time > 0.1
            or abs(t - self.base_stamp) > 100000000
            or self.frame != msg.header.frame_id
            or (self.stamp is not None and t <= self.stamp)
        ):
            if self.slip:
                self.slip.pending.clear()
            self.stats["base_or_timestamp_rejected"] += 1
            return
        if (
            msg.height != 1
            or msg.point_step != 12
            or msg.is_bigendian
            or [(f.name, f.offset, f.datatype) for f in msg.fields]
            != [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)]
        ):
            raise RuntimeError("Unknown marker cloud format")
        points = np.frombuffer(msg.data, dtype="<f4", count=3 * msg.width).reshape(
            -1, 3
        )
        tip = select(points * 1000, self.base)
        if tip is None:
            self.stats["missing_or_ambiguous"] += 1
            self.samples = 0
            self.previous = None
            if self.slip:
                self.slip.pending.clear()
            return
        recovered = False
        if self.xyz is not None and np.linalg.norm(tip - self.xyz) > 5:
            self.stats["jump"] += 1
            self.last_jump = dict(stamp=t, xyz_mm=tip.tolist())
            if (
                self.slip
                and self.previous is not None
                and now - self.last <= 0.12
                and self.slip.confirm(self.previous, self.xyz, self.stamp, tip, t)
            ):
                self.stats["slip_reacquired"] += 1
                recovered = True
                self.samples = 4
            else:
                self.samples = 0
                return
        elif self.slip:
            self.slip.pending.clear()
        if self.last is not None and now - self.last > 0.25:
            self.samples = 0
        self.previous = None if recovered else self.xyz
        self.stats["valid"] += 1
        self.samples += 1
        self.stamp, self.xyz, self.quat, self.last = t, tip, self.rotation, now

    def poll(self):
        import rclpy

        deadline = time.monotonic() + 0.025
        old = self.stamp
        while self.stamp == old and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=max(0, deadline - time.monotonic()))
        if self.last is None or time.monotonic() - self.last > 0.25 or self.samples < 5:
            return None
        return (
            self.stamp,
            self.quat,
            Rotation.from_quat(self.quat).inv().apply(self.xyz),
        )


if __name__ == "__main__":
    import rclpy

    rclpy.init()
    marker = Marker()
    positions = []
    gaps = []
    last = None
    start = time.monotonic()
    while time.monotonic() - start < 10:
        item = marker.poll()
        if item and marker.last != last:
            if last is not None:
                gaps.append(marker.last - last)
            last = marker.last
            positions.append(marker.xyz)
    print(dict(marker.stats), "max gap s", max(gaps, default=None))
    if not positions:
        raise SystemExit("No usable tip")
    print(
        "tip observations, mean mm, span mm",
        len(positions),
        np.mean(positions, 0),
        np.ptp(positions, 0),
    )
    marker.node.destroy_node()
    rclpy.shutdown()
