"""Measure all six HX711 channels on a running streamer with its controller disconnected."""
import argparse
import json
import os
import socket
import struct
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("seconds", type=int)
parser.add_argument("--port", type=int, default=5050)
args = parser.parse_args()
if args.seconds <= 0:
    parser.error("seconds must be positive")

frame = struct.Struct("=Qqd")
stats = [dict(reads=0, failures=0, max_dt_ms=0, gaps_over_50ms=0, gaps_over_90ms=0)
         for _ in range(6)]
previous = [None] * 6
pending = b""
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
    client.connect(f"\0spirob-hx711-{os.getuid()}-{args.port}")
    start = time.monotonic_ns()
    end = start + args.seconds * 10**9
    while (remaining := end - time.monotonic_ns()) > 0:
        client.settimeout(remaining / 1e9)
        try:
            data = client.recv(8192)
        except TimeoutError:
            break
        if not data:
            raise RuntimeError("streamer disconnected during measurement")
        pending += data
        consumed = len(pending) // frame.size * frame.size
        for motor, ns, kg in frame.iter_unpack(pending[:consumed]):
            row = stats[motor]
            if ns == 0:
                row["failures"] += 1
                continue
            if not start <= ns < end:
                continue
            row["reads"] += 1
            if previous[motor] is not None:
                dt = (ns - previous[motor]) / 1e6
                row["max_dt_ms"] = max(row["max_dt_ms"], dt)
                row["gaps_over_50ms"] += dt > 50
                row["gaps_over_90ms"] += dt > 90
            previous[motor] = ns
        pending = pending[consumed:]
print(json.dumps({"seconds": args.seconds, "sensors": stats}, indent=2))
