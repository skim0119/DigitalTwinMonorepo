import os
import selectors
import socket
import struct
import time
import unittest
from unittest.mock import Mock, patch

from service import Channel, Receiver
from natnet import BODY, MARKER, frame as unpack_frame, models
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
        with selectors.DefaultSelector() as selector:
            channel = Channel(selector, "poses")
            try:
                a, b = [], []
                with Reader(poses=a.append) as latest, Reader(poses=b.append, latest=False) as all_frames:
                    for reader in (latest, all_frames):
                        reader.poll(0)
                        for key, _ in selector.select(.1):
                            key.data(key.fileobj)
                    for i in (1, 2):
                        channel.forward(frame(i))
                    latest.poll(0)
                    all_frames.poll(0)
                    all_frames.poll(0)
                    self.assertEqual([m.poses[0].pose.position.x for m in a], [2])
                    self.assertEqual([m.poses[0].pose.position.x for m in b], [1, 2])
            finally:
                channel.close()

    def test_combined_packet(self):
        names = models(struct.pack("<HHIII8sI", 5, 24, 1, 1, 12, b"arm_tip", 62))
        body = BODY.pack(62, 1, 2, 3, 0, 0, 0, 1, 0, 1)
        marker = MARKER.pack(62 << 16, 4, 5, 6, .01, 0, 0)
        data = (struct.pack("<HHI", 7, 0, 42) + bytes(16)
                + struct.pack("<II", 2, 2*len(body)) + body + body[:-2] + bytes(2)
                + bytes(16) + struct.pack("<II", 1, len(marker)) + marker)
        seq, poses, cloud = unpack_frame(data, names, 123)
        self.assertEqual(poses[:16], HEADER.pack(42, 123))
        self.assertEqual(cloud[:16], poses[:16])
        self.assertEqual([p.name for p in message("poses", poses).poses], ["arm_tip"])
        self.assertEqual(message("cloud", cloud).data, struct.pack("<3f", 4, 5, 6))
        with self.assertRaises(ValueError):
            unpack_frame(data[:-1], names, 123)

    @patch("service.addresses", return_value={"eth0": "wired", "wlan0": "wifi"})
    @patch("service.Link")
    def test_handover(self, factory, ips):
        def make(dev, ip, host):
            return Mock(dev=dev, ip=ip, last=0, beat=0, started=time.monotonic())
        factory.side_effect = make
        receiver = Receiver(Mock(), "host", Mock(), Mock())
        receiver.update()
        self.assertEqual(list(receiver.links), ["eth0"])
        wired = receiver.links["eth0"]
        wired.receive.return_value = (1, b"pose", b"xyz")
        receiver.receive(wired)
        receiver.poses.forward.assert_called_once_with(b"pose")
        receiver.cloud.forward.assert_called_once_with(b"xyz")
        wired.last = time.monotonic() - .5
        receiver.update()
        wifi = receiver.links["wlan0"]
        wifi.receive.return_value = (2, b"p", b"m")
        receiver.receive(wifi)
        self.assertEqual(receiver.active, "wlan0")
        receiver.retry.clear()
        receiver.update()
        self.assertEqual(receiver.active, "wlan0")
        wired = receiver.links["eth0"]
        wired.receive.return_value = (3, b"p", b"m")
        receiver.receive(wired)
        receiver.update()
        self.assertEqual(receiver.active, "eth0")
        wifi.sock.close.assert_called_once()
        receiver.poses.clients = receiver.cloud.clients = set()
        receiver.update()
        self.assertFalse(receiver.links)

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED"), "Linux Pi sockets")
    @patch.dict(os.environ, SPIROB_MOCAP_NAMESPACE=f"loopback-{os.getpid()}")
    @patch("service.addresses", return_value={"eth0": "127.0.0.1"})
    @patch("natnet.socket.if_nametoindex", return_value=1)
    def test_unicast_loopback(self, index, ips):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as server, \
                selectors.DefaultSelector() as selector:
            server.bind(("127.0.0.1", 1510))
            server.settimeout(1)
            poses, cloud = Channel(selector, "poses"), Channel(selector, "cloud")
            receiver = Receiver(selector, "127.0.0.1", poses, cloud)
            a, b = [], []

            def tick():
                for key, _ in selector.select(.2):
                    key.data(key.fileobj)
                receiver.update()

            try:
                with Reader(poses=a.append, cloud=b.append) as reader:
                    reader.poll(0)
                    tick()
                    request, peer = server.recvfrom(512)
                    self.assertEqual(request[:2], bytes(2))
                    info = bytearray(283)
                    struct.pack_into("<HH", info, 0, 1, 279)
                    info[264:266] = b"\x04\x02"
                    server.sendto(info, peer)
                    tick()
                    self.assertEqual(server.recv(512), struct.pack("<HH", 4, 0))
                    server.sendto(struct.pack("<HHIII8sI", 5, 24, 1, 1, 12, b"arm_tip", 62), peer)
                    tick()
                    body = BODY.pack(62, 1, 2, 3, 0, 0, 0, 1, 0, 1)
                    marker = MARKER.pack(1, 4, 5, 6, .01, 0, 0)
                    packet = (struct.pack("<I", 7) + bytes(16)
                              + struct.pack("<II", 1, len(body)) + body + bytes(16)
                              + struct.pack("<II", 1, len(marker)) + marker + bytes(62))
                    server.sendto(struct.pack("<HH", 7, len(packet)) + packet, peer)
                    tick()
                    reader.poll(.1)
                    self.assertEqual(a[0].header.stamp, b[0].header.stamp)
                    self.assertEqual(a[0].poses[0].name, "arm_tip")
                    self.assertEqual(b[0].data, struct.pack("<3f", 4, 5, 6))
                tick()
                self.assertFalse(receiver.links)
            finally:
                receiver.close()
                poses.close()
                cloud.close()

    @patch("service.addresses", return_value={"wlan0": "wifi"})
    @patch("service.Link")
    def test_start_without_ethernet(self, factory, ips):
        receiver = Receiver(Mock(), "host", Mock(), Mock())
        receiver.update()
        factory.assert_called_once_with("wlan0", "wifi", "host")
        receiver.close()
