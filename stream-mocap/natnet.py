"""NatNet 4.2 unicast for the Pi. One input frame feeds both local sockets."""
import fcntl
import math
import socket
import struct
from pathlib import Path
import time

from stream_mocap import HEADER, SIZE, POSE

PING = b"Ping".ljust(256, b"\0") + bytes([0, 0, 0, 0, 4, 2, 0, 0, 0])
BODY = struct.Struct("<I8fH")
MARKER = struct.Struct("<I4fHf")


def models(data):
    names = {}
    offset = 8
    for _ in range(SIZE.unpack_from(data, 4)[0]):
        kind, size = struct.unpack_from("<II", data, offset)
        offset += 8
        end = offset + size
        if end > len(data):
            raise ValueError("Truncated model description")
        if kind == 1:
            stop = data.index(0, offset, end)
            if stop + 5 > end:
                raise ValueError("Missing rigid body ID")
            name = data[offset:stop]
            names[SIZE.unpack_from(data, stop + 1)[0]] = SIZE.pack(len(name)) + name
            name.decode()
        offset = end
    return names


def frame(data, names, stamp):
    seq = SIZE.unpack_from(data, 4)[0]
    header = HEADER.pack(seq, stamp)
    poses, cloud = bytearray(header), bytearray(header)
    offset = 8
    # Marker sets, legacy markers, rigid bodies, skeletons, assets, labeled markers.
    for section in range(6):
        count, length = struct.unpack_from("<II", data, offset)
        offset += 8
        end = offset + length
        if end > len(data):
            raise ValueError("Truncated NatNet section")
        if section == 2:
            if length != count * BODY.size:
                raise ValueError("Unexpected rigid body layout")
            for key, *pose, error, flags in BODY.iter_unpack(memoryview(data)[offset:end]):
                if key in names and flags & 1 and all(map(math.isfinite, pose)) and any(pose[3:]):
                    poses.extend(names[key])
                    poses.extend(POSE.pack(*pose))
        if section == 5:
            if length != count * MARKER.size:
                raise ValueError("Unexpected marker layout")
            for key, x, y, z, size, flags, residual in MARKER.iter_unpack(memoryview(data)[offset:end]):
                if all(map(math.isfinite, (x, y, z))):
                    cloud.extend(struct.pack("<3f", x, y, z))
        offset = end
    return seq, poses, cloud


def addresses():
    # Avoid launching a subprocess on the frame delivery thread.
    result = {}
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        for dev in ("eth0", "wlan0"):
            try:
                if (Path("/sys/class/net") / dev / "carrier").read_text().strip() != "1":
                    continue
                request = struct.pack("256s", dev.encode())
                reply = fcntl.ioctl(probe, 0x8915, request)  # Linux SIOCGIFADDR
                result[dev] = socket.inet_ntoa(reply[20:24])
            except OSError:
                continue  # Interface missing, down or still waiting for DHCP
    return result


class Link:
    def __init__(self, dev, ip, host):
        self.dev, self.ip, self.host = dev, ip, host
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind((ip, 0))
            self.sock.setblocking(False)
            self.sock.setsockopt(socket.SOL_SOCKET, 35, 1)  # Linux SO_TIMESTAMPNS
            self.sock.setsockopt(socket.IPPROTO_IP, 8, 1)  # IP_PKTINFO
            self.index = socket.if_nametoindex(dev)
            self.send(0, PING)
        except Exception:
            self.sock.close()
            raise
        self.names = None
        self.started = time.monotonic()
        self.last = self.beat = 0

    def send(self, kind, payload=b""):
        self.sock.sendto(struct.pack("<HH", kind, len(payload)) + payload, (self.host, 1510))

    def receive(self):
        data, control, _, peer = self.sock.recvmsg(65535, 128)
        if peer[0] != self.host or len(data) < 4:
            return
        fields = {(level, key): value for level, key, value in control}
        info = fields.get((socket.IPPROTO_IP, 8))
        if not info or SIZE.unpack_from(info)[0] != self.index:
            return
        kind, length = struct.unpack_from("<HH", data)
        if len(data) != length + 4:
            return
        if kind == 1:
            if len(data) < 283 or data[264:266] != b"\x04\x02" or data[278]:
                raise ValueError("Enable NatNet 4.2 unicast in Motive")
            self.send(4)
        elif kind == 5:
            self.names = models(data)
        elif kind == 7 and self.names is not None:
            sec, ns = struct.unpack("@ll", fields[socket.SOL_SOCKET, 35])
            stamp = sec * 10**9 + ns
            if not 0 <= time.time_ns() - stamp < 100_000_000:
                return
            if data[-6] & 2:  # Tracked models changed
                self.names = None
                self.send(4)
                return
            return frame(data, self.names, stamp)
