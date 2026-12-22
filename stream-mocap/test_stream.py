import os
import selectors
import socket
import struct
import time
import unittest
from contextlib import contextmanager
from unittest.mock import Mock, patch

from service import Channel
from stream_mocap import HEADER, Reader, message


def frame(seq):
    return struct.pack("<QqI7s7d", seq, time.time_ns(), 7, b"arm_tip", seq, 2, 3, 0, 0, 0, 1)


class StreamTest(unittest.TestCase):
    def test_layout(self):
        msg = message("poses", frame(3))
        self.assertEqual(msg.header.frame_id, "world")
        self.assertEqual(msg.poses[0].name, "arm_tip")
        self.assertEqual(msg.poses[0].pose.position.x, 3)
        self.assertEqual(msg.poses[0].pose.orientation.w, 1)
        data = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
        cloud = message("cloud", HEADER.pack(1, 42) + data)
        self.assertEqual((cloud.header.stamp.nanosec, cloud.width, cloud.row_step), (42, 2, 24))
        self.assertEqual(cloud.data, data)
        with self.assertRaises(ValueError):
            message("cloud", HEADER.pack(1, 42) + b"x")

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "Linux Pi sockets")
    @patch.dict(os.environ, SPIROB_MOCAP_NAMESPACE=f"test-{os.getpid()}")
    def test_shared_receiver(self):
        sources = []

        @contextmanager
        def fake(*args, **kwargs):
            rx, tx = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
            with rx, tx:
                sources.append(tx)
                yield rx, Mock(**{"poll.return_value": None})

        with patch("service.publisher", fake), selectors.DefaultSelector() as selector:
            channel = Channel(selector, "poses", {"host": "localhost"})

            def tick():
                for key, _ in selector.select(.1):
                    key.data(key.fileobj)
                channel.update()

            try:
                a, b = [], []
                with Reader(poses=a.append) as latest, Reader(poses=b.append, latest=False) as all_frames:
                    for reader in (latest, all_frames):
                        reader.poll(0)
                        tick()
                    self.assertEqual(len(sources), 1)
                    for i in (1, 2):
                        sources[0].send(frame(i))
                        tick()
                    latest.poll(0)
                    all_frames.poll(0)
                    all_frames.poll(0)
                    self.assertEqual([m.poses[0].pose.position.x for m in a], [2])
                    self.assertEqual([m.poses[0].pose.position.x for m in b], [1, 2])
                tick()
                self.assertEqual(sources[0].fileno(), -1)
            finally:
                channel.close()
