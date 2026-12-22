"""On-demand VRPN or NatNet poses via a private Unix datagram socket."""
import json
import os
import socket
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
