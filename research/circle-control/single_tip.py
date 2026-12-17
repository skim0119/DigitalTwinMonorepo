"""Position-only NatNet input for progress_pi. Standalone mode never opens motors."""

from collections import Counter, deque
import base64
import math
import time
import numpy as np
from scipy.spatial.transform import Rotation
from tip_filter import TipFilter


def select(points, base, previous=None, *, extended=False, stats=None):
    delta = np.asarray(points, float).reshape(-1, 3) - base
    region = (
        (np.linalg.norm(delta[:, :2], axis=1) < (155 if extended else 120))
        & (delta[:, 2] < (-170 if extended else -205))
        & (delta[:, 2] > -300)
    )
    candidates = delta[region]
    if not len(candidates):
        if stats is not None:
            stats["no_point_in_window"] += 1
        return None
    # NatNet may report both labeled and unlabeled copies of one point.
    lowest = candidates[np.argmin(candidates[:, 2])]
    if np.any(np.linalg.norm(candidates - lowest, axis=1) > 2):
        if stats is not None:
            stats["competing_points"] += 1
        return None
    tip = candidates.mean(axis=0)
    if previous is not None and np.linalg.norm(tip - previous) > 5:
        return None
    return tip


def tracked_tip(points, base, l3, tracker, t):
    """Associate the unlabelled point with its NatNet marker-set copy, in mm."""
    xyz = np.asarray(points, dtype=float).reshape(-1, 3) - base
    xyz = xyz[(np.linalg.norm(xyz[:, :2], axis=1) < 155)
              & (xyz[:, 2] > -300) & (xyz[:, 2] < -70)]
    if len(xyz) < 2:
        return None
    # On this stream each free marker also occurs in the combined cloud.
    # Body markers occur once. Never pick a link marker when the tip drops out.
    d = xyz[:, None] - xyz[None, :]
    dup = (np.sum(d*d, axis=-1) < .1**2).sum(axis=1) >= 2
    pts = xyz[dup]
    # Use the body only to disambiguate initialization. A rigid body's
    # reported origin can move far from its markers as the arm bends.
    if tracker.stamp is None and l3 is not None:
        pts = pts[np.linalg.norm(pts - l3, axis=1) > 50]
    if not len(pts):
        return None
    if tracker.stamp is None:
        if l3 is None:
            return None
        # When a body temporarily loses its label, several markers can occur
        # twice. Only bootstrap from one isolated distal cluster in this case.
        if np.any(np.linalg.norm(pts - pts[0], axis=1) > 2):
            distal = pts[pts[:, 2] < -205]
            if not len(distal) or np.any(pts[pts[:, 2] >= -205, 2] < -195):
                return None
            pts = distal
        seed = pts[0]
    else:
        dt = (t - tracker.stamp) * 1e-9
        if not 0 < dt < .25:
            return None
        position, velocity = tracker.state
        prediction = position + min(dt, .05) * velocity
        distance = np.linalg.norm(pts - prediction, axis=1)
        best = np.argmin(distance)
        seed = pts[best]
        if np.linalg.norm(seed - position) > 5 + 700 * dt:
            return None
        pts = pts[distance <= distance[best] + 8]
    if np.any(np.linalg.norm(pts - seed, axis=1) > 2):
        return None
    return pts.mean(axis=0)


def stamp(msg):
    return msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec


def pose_record(msg):
    bodies = []
    for body in msg.poses:
        if not body.name.startswith("arm_"):
            continue
        p, q = body.pose.position, body.pose.orientation
        values = [x if math.isfinite(x) else None for x in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)]
        bodies.append(dict(name=body.name, position_m=values[:3], quaternion_xyzw=values[3:]))
    return dict(kind="arm_poses", stamp=stamp(msg), frame_id=msg.header.frame_id, bodies=bodies)


class SlipGate:
    """Confirm a short continuation of measured motion across a dropout (mm, ns)."""

    def __init__(self):
        self.pending = []
        self.confirmed = ()

    def confirm(self, previous, anchor, stamp_ns, tip, t):
        # Only the first candidate must be near the last trusted position.
        # Later points must form a continuous track. Never extrapolate a pose.
        dt = (t - stamp_ns) / 1e9
        displacement = tip - anchor
        distance = np.linalg.norm(displacement)
        if not (0 < dt <= 0.18 and 5 < distance <= 5 + 700 * dt):
            self.pending.clear()
            return False
        if not self.pending:
            axis = anchor - previous
            length = np.linalg.norm(axis)
            if (
                dt > 0.12
                or distance > min(20, 5 + 500 * dt)
                or length < 0.5
                or displacement @ axis < 0.5 * distance * length
            ):
                return False
        else:
            last_t, last_tip = self.pending[-1]
            gap = (t - last_t) / 1e9
            step = tip - last_tip
            heading = last_tip - anchor
            if (
                not 0 < gap <= 0.07
                or np.linalg.norm(step) > min(20, 3 + 700 * gap)
                or step @ heading < -2 * np.linalg.norm(heading)
            ):
                self.pending.clear()
                return False
        self.pending.append((t, tip))
        if (
            len(self.pending) >= 5
            and t - self.pending[0][0] >= 12_000_000
            and np.linalg.norm(tip - self.pending[0][1]) >= 1
        ):
            self.confirmed = tuple(self.pending)
            self.pending.clear()
            return True
        return False


def retain_heading(history, t, tip):
    """Keep 30 ms of motion, retaining one predecessor across gaps up to 70 ms."""
    history.append((t, tip))
    while len(history) > 2 and t - history[0][0] > 30_000_000:
        history.popleft()
    if t - history[0][0] > 70_000_000:
        history.popleft()


class Marker:
    rigid_tip = False

    def __init__(self, *, allow_slip=False, kalman=False, mocap_log=None):
        self.mocap_log = mocap_log
        self.has_l3 = False
        self.filter = TipFilter() if kalman else None
        self.observations = deque(maxlen=256)
        self.slip = SlipGate() if allow_slip else None
        self.history = deque(maxlen=32)
        self.last_jump = None
        self.jump_log = deque(maxlen=128)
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
        if not self.rigid_tip:
            self.node.create_subscription(
                PointCloud2, "/spirob_natnet/pointCloud", self.cloud, q
            )

    def reference(self, msg):
        # Latch for this session, including frames where the body drops out.
        self.l3 = None
        for body in msg.poses:
            if body.name == "arm_L3":
                self.has_l3 = True
                p = body.pose.position
                pos = 1000 * np.array([p.x, p.y, p.z])
                if np.isfinite(pos).all():
                    self.l3 = pos
        if self.mocap_log is not None:
            self.mocap_log(pose_record(msg))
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
        if self.rigid_tip:
            self.rigid_sample(msg)

    def rigid_sample(self, msg):
        t = stamp(msg)
        if self.stamp is not None and t <= self.stamp:
            self.stats["base_or_timestamp_rejected"] += 1
            return
        tips = [b for b in msg.poses if b.name == "arm_tip"]
        bases = [b for b in msg.poses if b.name == "arm_base"]
        tip = None
        if self.base is not None and len(bases) == len(tips) == 1:
            p, q = tips[0].pose.position, tips[0].pose.orientation
            delta = 1000 * np.array([p.x, p.y, p.z]) - self.base
            if (np.isfinite(delta).all() and np.linalg.norm(delta[:2]) < 155
                    and -300 < delta[2] < -70
                    and abs(np.linalg.norm([q.x, q.y, q.z, q.w]) - 1) < .01):
                tip = delta
        self.accept(t, tip, time.monotonic())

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
            if self.filter:
                self.filter.missing()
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
        if self.mocap_log is not None:
            self.mocap_log(dict(kind="marker_cloud", stamp=t, frame_id=msg.header.frame_id,
                                base_stamp=self.base_stamp, count=msg.width,
                                xyz_m_f32le_b64=base64.b64encode(points.tobytes()).decode("ascii")))
        candidates = points * 1000
        if self.has_l3 and self.filter is not None:
            l3 = None if self.l3 is None else self.l3 - self.base
            tip = tracked_tip(candidates, self.base, l3, self.filter, t)
        else:
            tip = select(candidates, self.base, extended=self.filter is not None, stats=self.stats)
        self.accept(t, tip, now)

    def accept(self, t, tip, now):
        if self.filter:
            self.observations.append(
                dict(stamp=t, raw_mm=None if tip is None else tip.tolist())
            )
        if tip is None:
            if self.filter:
                self.filter.missing()
            self.stats["missing_or_ambiguous"] += 1
            self.samples = 0
            self.history.clear()
            if self.slip:
                self.slip.pending.clear()
            return
        recovered = False
        if self.filter:
            filtered = self.filter.update(t, tip)
            if filtered is None:
                self.stats["pending"] += 1
                self.samples = 0
                return
            tip = filtered
            self.observations[-1]["filtered_mm"] = tip.tolist()
            if self.filter.recovered:
                self.samples = 4
                self.stats["kalman_reacquired"] += 1
        elif self.xyz is not None and np.linalg.norm(tip - self.xyz) > 5:
            self.stats["jump"] += 1
            self.last_jump = dict(stamp=t, xyz_mm=tip.tolist())
            self.jump_log.append(self.last_jump)
            if (
                self.slip
                and self.history
                and now - self.last <= 0.18
                and self.slip.confirm(self.history[0][1], self.xyz, self.stamp, tip, t)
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
        if recovered:
            self.history.clear()
            self.history.extend(self.slip.confirmed[:-1])
        retain_heading(self.history, t, tip)
        self.stats["valid"] += 1
        self.samples += 1
        self.stamp, self.xyz, self.quat, self.last = t, tip, self.rotation, now

    def poll(self):
        import rclpy

        deadline = time.monotonic() + 0.025
        old = self.stamp
        while self.stamp == old and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=max(0, deadline - time.monotonic()))
        if (
            self.stamp == old
            or self.last is None
            or time.monotonic() - self.last > 0.25
            or self.samples < 5
        ):
            return None
        return (
            self.stamp,
            self.quat,
            Rotation.from_quat(self.quat).inv().apply(self.xyz),
        )


class RigidTip(Marker):
    """Only accept the named arm_tip and arm_base from a single /poses frame."""

    rigid_tip = True


if __name__ == "__main__":
    import rclpy

    rclpy.init()
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--kalman", action="store_true")
    marker = Marker(kalman=parser.parse_args().kalman)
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
        marker.observations.clear()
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
