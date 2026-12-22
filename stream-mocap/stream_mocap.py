"""On-demand VRPN or NatNet poses via a private Unix datagram socket."""
import json
import os
import select
import socket
import time
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "stream-mocap/build/native/stream-mocap"


def settings():
    return json.loads((ROOT / "pins.json").read_text())["mocap"]


HEADER = struct.Struct("<Qq")
SIZE = struct.Struct("<I")
POSE = struct.Struct("<7d")


def decode(packet):
    seq, stamp = HEADER.unpack_from(packet)
    offset = HEADER.size
    bodies = {}
    while offset < len(packet):
        length, = SIZE.unpack_from(packet, offset)
        offset += SIZE.size
        name = packet[offset:offset + length].decode()
        offset += length
        bodies[name] = POSE.unpack_from(packet, offset)
        offset += POSE.size
    return seq, stamp, bodies


@contextmanager
def publisher(host, *, paired=False, natnet_interface=None, cloud=False):
    if cloud and not natnet_interface:
        raise ValueError("Clouds require a NatNet interface")
    if paired and natnet_interface is not None:
        raise ValueError("The ROS mirror supports VRPN only")
    reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    with reader, writer:
        fd = writer.fileno()
        env = os.environ.copy()
        if paired:
            env["SPIROB_BENCHMARK_FD"] = str(fd)
            binary = ROOT / "ros2/install/motion_capture_tracking/lib/motion_capture_tracking/motion_capture_tracking_node"
            command = [binary, "--ros-args", "-p", f"hostname:={host}",
                       "-r", "__node:=spirob_pose_benchmark"]
            for topic in ("poses", "tf", "tf_static", "pointCloud"):
                command.extend(["-r", f"/{topic}:=/spirob_benchmark/{topic}"])
        else:
            command = [BINARY, host, str(fd)]
            if natnet_interface is not None:
                command.append(natnet_interface)
            if cloud:
                command.append("--cloud")
        with subprocess.Popen(command, pass_fds=(fd,), env=env) as process:
            writer.close()
            try:
                yield reader, process
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


# Linux abstract sockets disappear with the service. Restrict both ends to
# the same Pi account, even if another user binds the name before startup.
def address(kind):
    namespace = os.getenv("SPIROB_MOCAP_NAMESPACE", "spirob")
    return f"\0{namespace}.{os.getuid()}.{kind}"


def same_user(sock):
    _, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    return uid == os.getuid()


def message(kind, data):
    """Keep the pose and packed XYZ layouts used by the recording callbacks."""
    from types import SimpleNamespace as Record
    _, stamp = HEADER.unpack_from(data)
    sec, nanosec = divmod(stamp, 10**9)
    header = Record(frame_id="world", stamp=Record(sec=sec, nanosec=nanosec))
    if kind == "cloud":
        xyz = data[HEADER.size:]
        if len(xyz) % 12:
            raise ValueError("Truncated XYZ cloud")
        fields = [Record(name=k, offset=i*4, datatype=7, count=1) for i, k in enumerate("xyz")]
        return Record(header=header, fields=fields, width=len(xyz)//12, height=1,
                      point_step=12, row_step=len(xyz), is_bigendian=False, data=xyz)
    poses = []
    for name, (x, y, z, qx, qy, qz, qw) in decode(data)[2].items():
        pose = Record(position=Record(x=x, y=y, z=z),
                      orientation=Record(x=qx, y=qy, z=qz, w=qw))
        poses.append(Record(name=name, pose=pose))
    return Record(header=header, poses=poses)


class Reader:
    """Poll local streams for fresh samples. Control clients use latest only."""
    def __init__(self, *, poses=None, cloud=None, latest=True):
        self.callbacks = {k: cb for k, cb in (("poses", poses), ("cloud", cloud)) if cb}
        self.sockets = {}
        self.latest = latest
        self.retry = 0

    def poll(self, timeout):
        if len(self.sockets) < len(self.callbacks) and time.monotonic() >= self.retry:
            self.retry = time.monotonic() + .25
            for kind in self.callbacks.keys() - self.sockets.keys():
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                sock.setblocking(False)
                try:
                    sock.connect(address(kind))
                    if not same_user(sock):
                        raise PermissionError("Unexpected stream-mocap service owner")
                except (ConnectionRefusedError, BlockingIOError):
                    sock.close()
                    continue
                self.sockets[kind] = sock
        ready, _, _ = select.select(list(self.sockets.values()), [], [], timeout)
        for kind, sock in list(self.sockets.items()):
            if sock not in ready:
                continue
            packet = None
            try:
                for _ in range(128 if self.latest else 1):
                    packet = sock.recv(262144)
                    if not packet:
                        break
            except BlockingIOError:
                pass
            except ConnectionError:
                packet = b""
            if packet == b"":
                self.sockets.pop(kind).close()
            elif packet:
                age = time.time_ns() - HEADER.unpack_from(packet)[1]
                if 0 <= age < 100_000_000:
                    self.callbacks[kind](message(kind, packet))

    def close(self):
        for sock in self.sockets.values():
            sock.close()
        self.sockets.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
