"""Compare simultaneous NatNet 4.2 pose + marker delivery on Linux interfaces."""
import argparse
import csv
import json
import subprocess
import math
import select
import socket
import struct
import time
from uuid import uuid4

from mocap import ROOT, positive, settings
from timing import distribution


def query(sock, host, command):
    sock.settimeout(3)
    payload = b""
    if command == 0:
        payload = b"Ping".ljust(256, b"\0") + bytes([0, 0, 0, 0, 4, 2, 0, 0, 0])
    sock.sendto(struct.pack("<HH", command, len(payload)) + payload, (host, 1510))
    while True:
        data, peer = sock.recvfrom(65535)
        if peer[0] == host and data[:2] == struct.pack("<H", command + 1):
            return data


def body_id(data, name):
    offset = 8
    for _ in range(struct.unpack_from("<I", data, 4)[0]):
        kind, size = struct.unpack_from("<II", data, offset)
        offset += 8
        if kind == 1 and data.startswith(name.encode() + b"\0", offset):
            return struct.unpack_from("<I", data, data.index(0, offset) + 1)[0]
        offset += size
    raise ValueError(f"No model for {name}")


def decode(data, target):
    _, size, frame = struct.unpack_from("<HHI", data)
    if size + 4 != len(data):
        raise ValueError("Incomplete frame")
    offset = 8
    pose = None
    markers = []
    # 4.2 sections have count and byte length. Skip variable-size sections.
    for section in range(6):
        count, length = struct.unpack_from("<II", data, offset)
        offset += 8
        if section == 2:
            for i in range(count):
                body, *values, error, flags = struct.unpack_from("<I8fH", data, offset + i*38)
                if body == target and flags & 1 and all(map(math.isfinite, values)):
                    pose = values
        if section == 5:
            for i in range(count):
                key, x, y, z = struct.unpack_from("<I3f", data, offset + i*26)
                if all(map(math.isfinite, (x, y, z))):
                    markers.append((key, x, y, z))
        offset += length
    return frame, pose, markers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=positive, default=120)
    parser.add_argument("--body", default="arm_tip")
    args = parser.parse_args()
    host = settings()["host"]
    readers, commands = {}, []
    for dev in ("eth0", "wlan0"):
        cmd = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        commands.append(cmd)
        addresses = subprocess.check_output(["ip", "-j", "-4", "addr", "show", dev])
        cmd.bind((json.loads(addresses)[0]["addr_info"][0]["local"], 0))
        info = query(cmd, host, 0)
        if info[264:266] != bytes([4, 2]):
            raise ValueError("Expected NatNet 4.2")
        port, multicast, group = struct.unpack_from("<H?4s", info, 276)
        if dev == "eth0":
            target = body_id(query(cmd, host, 4), args.body)
        # Unicast data returns to the requesting UDP port.
        sock = cmd
        if multicast:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, dev.encode())
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", port))
        # Linux SO_TIMESTAMPNS on the 64-bit Pi.
        sock.setsockopt(socket.SOL_SOCKET, 35, 1)
        # IP_PKTINFO reveals broadcast overrides even when Motive advertises multicast.
        sock.setsockopt(socket.IPPROTO_IP, 8, 1)
        if multicast:
            membership = struct.pack("=4s4si", group, bytes(4), socket.if_nametoindex(dev))
            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, membership)
        sock.setblocking(False)
        readers[sock] = dev
    mode = "multicast" if multicast else "unicast"
    folder = ROOT / "data/staging" / f"natnet-paths-{uuid4().hex[:10]}"
    folder.mkdir(parents=True)
    print(folder.name, target, flush=True)
    rows = {dev: [] for dev in readers.values()}
    start = time.monotonic_ns() + 3_000_000_000
    end = start + int(args.duration*1e9)
    metadata = dict(vars(args), host=host, advertised_mode=mode, target=target, start=start, end=end)
    (folder / "settings.json").write_text(json.dumps(metadata))
    heartbeat = 0
    packets = []
    destinations = {dev: set() for dev in readers.values()}
    try:
        while time.monotonic_ns() < end:
            if not multicast and time.monotonic() >= heartbeat:
                for cmd in commands:
                    cmd.sendto(struct.pack("<HH", 10, 0), (host, 1510))
                heartbeat = time.monotonic() + .5
            for sock in select.select(list(readers), [], [], .1)[0]:
                data, ancillary, _, peer = sock.recvmsg(65535, 128)
                now = time.monotonic_ns()
                if peer[0] != host or data[:2] != b"\x07\x00":
                    continue
                sec, ns = struct.unpack("@ll", next(v for level, k, v in ancillary
                                                   if level == socket.SOL_SOCKET and k == 35))
                pktinfo = next(v for level, k, v in ancillary
                            if level == socket.IPPROTO_IP and k == 8)
                dev = socket.if_indextoname(struct.unpack_from("I", pktinfo)[0])
                if dev != readers[sock]:
                    raise RuntimeError(f"Unexpected ingress on {dev} for {readers[sock]}")
                destinations[dev].add(socket.inet_ntoa(pktinfo[-4:]))
                packets.append((readers[sock], now, sec*10**9 + ns, data))
    finally:
        for sock in set(readers).union(commands):
            sock.close()
        with (folder / "frames.csv").open("w") as f:
            writer = csv.writer(f)
            writer.writerow(["interface", "receive_ns", "frame", "pose", "markers", "kernel_ns"])
            for dev, now, kernel, data in packets:
                frame, pose, markers = decode(data, target)
                writer.writerow([dev, now, frame, pose, markers, kernel])
                if pose and markers and start <= now < end:
                    rows[dev].append((now, frame, kernel))
    result, arrivals = {}, []
    for dev, samples in rows.items():
        times = [start] + [t for t, _, _ in samples] + [end]
        gaps = [(b-a)/1e6 for a, b in zip(times, times[1:])]
        first = {}
        for t, frame, kernel in samples:
            first.setdefault(frame, kernel)
        arrivals.append(first)
        result[dev] = dict(destinations=sorted(destinations[dev]), unique=len(first), hz=len(first)/args.duration,
                           gap_ms=distribution(gaps, 100),
                           kernel_gap_ms=distribution([(b[2]-a[2])/1e6
                               for a, b in zip(samples, samples[1:])], 100))
    wired, wifi = arrivals
    delays = [(wifi[k]-wired[k])/1e6 for k in wired.keys() & wifi.keys()]
    result.update(matched=len(delays), wifi_minus_wired_ms=distribution(delays, 100))
    report = json.dumps(result, indent=2)
    (folder / "summary.json").write_text(report)
    print(report)
    if not delays:
        raise SystemExit("No matching frames. Check Motive and both interface routes.")


if __name__ == "__main__":
    main()
