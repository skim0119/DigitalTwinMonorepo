"""Print the latest motion capture poses at 10 Hz."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", action="extend", nargs="+",
        help="Rigid body names to watch (default: all arm_* bodies)",
    )
    args = parser.parse_args()

    import time
    from stream_mocap import Reader

    latest = dict.fromkeys(args.name or ())

    def receive(msg):
        for body in msg.poses:
            if body.name in latest or (args.name is None and body.name.startswith("arm_")):
                latest[body.name] = body.pose

    def report():
        lines = []
        for name, pose in latest.items():
            if pose is None:
                lines.append(f"{name}: waiting for pose")
                continue
            p, q = pose.position, pose.orientation
            lines.append(
                f"{name}: position (x, y, z)=({p.x:.6f}, {p.y:.6f}, {p.z:.6f}) "
                f"quaternion (x, y, z, w)=({q.x:.6f}, {q.y:.6f}, {q.z:.6f}, {q.w:.6f})"
            )
        print("\n".join(lines) or "Waiting for arm_* poses", flush=True)

    try:
        with Reader(poses=receive) as reader:
            while True:
                deadline = time.monotonic() + .1
                while time.monotonic() < deadline:
                    reader.poll(max(0, deadline-time.monotonic()))
                report()
                latest = dict.fromkeys(args.name or ())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
