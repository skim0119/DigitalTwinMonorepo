"""Measure valid VRPN pose arrival gaps on the Pi's current route."""
import argparse
import json
import socket
import subprocess
import time
from uuid import uuid4

from mocap import ROOT, decode, positive, publisher, save_rows, settings, valid
from protocols import summarize


def route(host):
    return json.loads(subprocess.check_output(["ip", "-j", "route", "get", host]))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=positive, default=300)
    parser.add_argument("--body", default="arm_tip")
    args = parser.parse_args()
    host = settings()["host"]
    session = time.strftime("vrpn-%Y%m%dT%H%M%SZ-", time.gmtime()) + uuid4().hex[:8]
    folder = ROOT / "data/staging" / session
    folder.mkdir(parents=True)
    initial = route(host)
    print(session, initial, flush=True)
    metadata = dict(vars(args), host=host, route=initial, revision=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
    rows = []
    deadline = time.monotonic_ns() + 20_000_000_000
    try:
        with publisher(host) as (sock, process):
            sock.settimeout(.1)
            while time.monotonic_ns() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("VRPN publisher exited")
                try:
                    seq, stamp, poses = decode(sock.recv(262144))
                except socket.timeout:
                    continue
                if valid(poses.get(args.body)):
                    now = time.monotonic_ns()
                    if not rows:
                        start = now + 3_000_000_000
                        deadline = start + int(args.duration * 1e9)
                        connections = subprocess.check_output(["ss", "-tunp"], text=True)
                        metadata["connections"] = [line for line in connections.splitlines()
                                                   if f"pid={process.pid}," in line]
                        (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
                        print(metadata["connections"], flush=True)
                    rows.append((now, stamp, time.time_ns(), seq))
    finally:
        save_rows(folder / "vrpn.csv", rows)
    if not rows:
        raise RuntimeError(f"No valid {args.body} in 20 seconds")
    result = summarize(rows, start, deadline)
    result.update(start_monotonic_ns=start, end_monotonic_ns=deadline, final_route=route(host))
    report = json.dumps(result, indent=2)
    (folder / "summary.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
