import io
import struct
import unittest
from unittest.mock import MagicMock, patch

from mac_wand import Multicast, natnet


class MulticastTest(unittest.TestCase):
    def test_sender_models_and_frames(self):
        stream, command = MagicMock(), MagicMock()
        for sock in (stream, command):
            sock.__enter__.return_value = sock
        peer = ("192.0.2.5", 1511)

        def packet(kind, body):
            return struct.pack("<HH", kind, len(body)) + body, peer

        def section(data):
            return struct.pack("<II", int(bool(data)), len(data)) + data

        name = "arm_webcam_right"
        command.recvfrom.return_value = packet(
            5,
            struct.pack("<I", 1)
            + section(name.encode() + b"\0" + struct.pack("<I", 9)),
        )
        body = natnet.BODY.pack(9, 0, 0, 0, 0, 0, 0, 1, 0, 1)
        stream.recvfrom.return_value = packet(
            7,
            struct.pack("<I", 4)
            + section(b"") * 2
            + section(body)
            + section(b"") * 3
            + b"\0" * 6,
        )
        with (
            patch("threading.Thread.start"),
            patch("socket.socket", side_effect=[stream, command]),
            patch("select.select") as ready,
        ):
            listener = Multicast(name, io.StringIO(), "239.255.42.99", "0.0.0.0", 1511)
            batches = iter([[stream], [command], [stream]])

            def poll(*args):
                batch = next(batches, None)
                if not batch:
                    listener.done.set()
                return batch or [], [], []

            ready.side_effect = poll
            listener.listen()
            self.assertEqual(len(listener.poses), 1)
            self.assertEqual(listener.issue, "")
            command.sendto.assert_called_once_with(
                struct.pack("<HH", 4, 0), (peer[0], 1510)
            )
