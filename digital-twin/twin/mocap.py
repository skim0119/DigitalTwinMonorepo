"""Forward virtual measurements to the experiment runner."""

import struct
import threading
import time
from types import SimpleNamespace

from instrumentation import Mocap as Camera


class Mocap(Camera):
    def __init__(self, robot, runner, settings, seed):
        super().__init__(robot, settings, seed)
        self.runner = runner
        self.latest_received_s = 0.0
        self.latest_lock = threading.Lock()

    @staticmethod
    def cloud(stamp, frame, points):
        fields = [
            SimpleNamespace(name=name, offset=i * 4, datatype=7, count=1)
            for i, name in enumerate("xyz")
        ]
        data = b"".join(struct.pack("<fff", *point) for point in points)
        header = SimpleNamespace(
            stamp=SimpleNamespace(
                sec=stamp // 1_000_000_000, nanosec=stamp % 1_000_000_000
            ),
            frame_id=frame,
        )
        return SimpleNamespace(
            width=len(points),
            height=1,
            fields=fields,
            is_bigendian=False,
            point_step=12,
            row_step=len(data),
            data=data,
            header=header,
        )

    def update(self, now):
        with self.latest_lock:
            delivered = super().update(now, time.time_ns())
            if delivered:
                self.latest_received_s = time.monotonic()
        for stamp, poses in delivered:
            if poses:
                self.runner.on_point_cloud(
                    self.cloud(
                        stamp, self.settings["frame"], [p[:3] for p in poses.values()]
                    )
                )
                received = time.monotonic()
                for name, pose in poses.items():
                    self.runner.on_pose(
                        received, stamp, self.settings["frame"], name, pose
                    )
                self.runner.mocap_ready.set()

    def snapshot(self):
        with self.latest_lock:
            return self.latest_received_s, self.latest.copy()
