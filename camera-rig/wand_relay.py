"""Read-only camera calibration feed from the Pi's existing mocap service."""

import base64
import json
import select
import sys
import time
from stream_mocap import Reader


def stamp(frame):
    t = frame.header.stamp
    return t.sec * 10**9 + t.nanosec


def relay(name):
    current = {}
    last = 0

    def poses(f):
        for body in f.poses:
            if body.name == name:
                p, q = body.pose.position, body.pose.orientation
                current["pose"] = (stamp(f), [p.x, p.y, p.z, q.x, q.y, q.z, q.w])

    def cloud(f):
        current["cloud"] = (stamp(f), f.data)

    with Reader(poses=poses, cloud=cloud) as reader:
        while True:
            reader.poll(0.01)
            if select.select([sys.stdin], [], [], 0)[0]:
                request = sys.stdin.readline()
                if not request:
                    return
                print(json.dumps(["clock", int(request), time.time_ns()]), flush=True)
            now = time.time_ns()
            if now - last < 10_000_000 or "cloud" not in current:
                continue
            t, data = current.pop("cloud")
            at, pose = current.get("pose", (0, None))
            print(
                json.dumps(
                    [
                        "frame",
                        t,
                        at,
                        pose if abs(t - at) < 20_000_000 else None,
                        base64.b64encode(data).decode(),
                    ]
                ),
                flush=True,
            )
            last = now


if __name__ == "__main__":
    relay(sys.argv[1])
