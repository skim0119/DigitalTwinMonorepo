"""Subscribe to stream-mocap and emit plain pose rows."""
import logging
import math
import struct
import time

POINT_FIELD_FLOAT32 = 7


def cloud_points(msg):
    fields = {field.name: field for field in msg.fields}
    if any(axis not in fields or fields[axis].datatype != POINT_FIELD_FLOAT32 or fields[axis].count != 1
           for axis in "xyz"):
        raise ValueError("Expected FLOAT32 XYZ fields in marker cloud.")
    offsets = [fields[axis].offset for axis in "xyz"]
    unpack = struct.Struct(">f" if msg.is_bigendian else "<f").unpack_from
    for row in range(msg.height):
        for column in range(msg.width):
            start = row * msg.row_step + column * msg.point_step
            values = [unpack(msg.data, start + offset)[0] for offset in offsets]
            yield [value if math.isfinite(value) else None for value in values]


def receive_poses(emit, stop, ready, *, active=None):
    from stream_mocap import Reader

    def receive(msg):
        now = time.monotonic()
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        for body in msg.poses:
            p, q = body.pose.position, body.pose.orientation
            values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
            if all(map(math.isfinite, values)) and sum(value**2 for value in values[3:]) > 0:
                emit(now, stamp, msg.header.frame_id, body.name, values)
                if not ready.is_set():
                    ready.set()
                    logging.getLogger(__name__).info("Mocap ready: received first valid pose (%s).", body.name)

    with Reader(poses=receive, latest=False) as reader:
        while not stop.is_set():
            if active is not None and not active():
                reader.close()
                stop.wait(.1)
            else:
                reader.poll(.1)
