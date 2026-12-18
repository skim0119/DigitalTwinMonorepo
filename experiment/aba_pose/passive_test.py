"""Live sensor test. Reads ROS and load telemetry only. Never opens the motor controller."""

import json, socket, time, sys
import numpy as np
from supervisor import Supervisor, world_frame


def main(path):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from motion_capture_tracking_interfaces.msg import NamedPoseArray
    from controller import BASE

    s = Supervisor()
    rclpy.init()
    node = rclpy.create_node("aba_sensor_shadow")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    count = 0

    def callback(m):
        nonlocal count
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1.0e-9
        s.frame_in(world_frame(m), stamp, time.monotonic())
        count += 1

    node.create_subscription(
        NamedPoseArray,
        "/poses",
        callback,
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
    )
    loads = None
    last_stamp = None
    request = received = start = time.monotonic()
    begin = last = None
    sent = 0
    done = 0
    try:
        with open(path, "x") as f:
            while time.monotonic() - start < 40:
                rclpy.spin_once(node, timeout_sec=0.008)
                now = time.monotonic()
                if now - request > 0.055:
                    sock.sendto(b"hx711", ("127.0.0.1", 5050))
                    request = now
                try:
                    packet = np.fromstring(sock.recv(2048).decode(), sep=" ").reshape(
                        6, 2
                    )
                    if last_stamp is None or (packet[:, 0] > last_stamp).all():
                        last_stamp = packet[:, 0].copy()
                        received = now
                        loads = packet[:, 1].copy()
                except BlockingIOError:
                    pass
                if now - received > 0.235:
                    raise RuntimeError("load telemetry timeout")
                if loads is None or s.frame is None:
                    continue
                if begin is None:
                    begin = now
                if sent < 104 and s.due(now, begin + sent * 0.25, last):
                    s.request(now, loads)
                    last = now
                    sent += 1
                proposed, e = s.refresh(now, loads)
                if e is not None:
                    j, stage, g, k, z, u, ref = e
                    done += 1
                    f.write(
                        json.dumps(
                            dict(
                                j=j,
                                phase=stage,
                                age=now - s.source,
                                frame_age_on_request=last - s.source,
                                loads=loads.tolist(),
                                observed=z.tolist(),
                                proposed=u.tolist(),
                                attenuated=proposed.tolist(),
                                history=k,
                                ref=ref.tolist(),
                            )
                        )
                        + "\n"
                    )
                    f.flush()
                # No motors and no applied commands. Reset to the nominal observer input.
                s.command = BASE.copy()
                if done == 104:
                    break
    finally:
        print("live frames", count, "decisions", done, "fault", s.fault, flush=True)
        sock.close()
        node.destroy_node()
        rclpy.shutdown()
        s.close()
    if done != 104:
        raise RuntimeError("short test")


if __name__ == "__main__":
    main(sys.argv[1])
