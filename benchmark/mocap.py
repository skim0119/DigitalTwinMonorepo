"""Compare ROS 2 and direct socket delivery of the same VRPN frames."""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from uuid import uuid4

from timing import compare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "stream-mocap"))
from stream_mocap import PACKAGE, decode, publisher


def valid(values):
    return values and all(map(math.isfinite, values)) and any(values[3:])


def save_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["receive_monotonic_ns", "bridge_ns", "receive_wall_ns", "sequence"])
        writer.writerows(rows)


def collect(sock, body, ready, stop, output):
    # The parent handles Ctrl-C and asks both receivers to save their samples.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    rows = []
    sock.settimeout(.1)
    while not stop.is_set():
        try:
            seq, stamp, poses = decode(sock.recv(262144))
        except socket.timeout:
            continue
        if valid(poses.get(body)):
            rows.append((time.monotonic_ns(), stamp, time.time_ns(), seq))
            if len(rows) == 1:
                ready.set()
    save_rows(output, rows)


def measure(args, host, folder):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from motion_capture_tracking_interfaces.msg import NamedPoseArray

    ros = []

    def receive(msg):
        poses = {}
        for body in msg.poses:
            p, q = body.pose.position, body.pose.orientation
            poses[body.name] = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        if valid(poses.get(args.body)):
            stamp = msg.header.stamp
            ros.append((time.monotonic_ns(), stamp.sec*10**9 + stamp.nanosec,
                        time.time_ns(), 0))

    ctx = mp.get_context("spawn")
    ready, stop = ctx.Event(), ctx.Event()
    output = folder / "stream.csv"
    rclpy.init(args=[])
    node = rclpy.create_node("spirob_benchmark_reader")
    node.create_subscription(NamedPoseArray, "/spirob_benchmark/poses", receive,
                             qos_profile_sensor_data)
    try:
        with publisher(host, paired=True) as (sock, source):
            worker = ctx.Process(target=collect, args=(sock, args.body, ready, stop, output))
            worker.start()
            try:
                deadline = time.monotonic() + 20
                start = None
                while True:
                    rclpy.spin_once(node, timeout_sec=.05)
                    if source.poll() is not None or not worker.is_alive():
                        raise RuntimeError("A receiver or the mocap publisher exited")
                    if start is None:
                        if ready.is_set() and ros:
                            start = time.monotonic_ns() + 3_000_000_000
                            end = start + int(args.duration * 1e9)
                            print(f"Receiving {args.body}. Warming up for 3 s, then measuring for {args.duration:g} s.", flush=True)
                        elif time.monotonic() > deadline:
                            raise RuntimeError(f"No valid {args.body} on both paths within 20 s")
                    elif time.monotonic_ns() >= end + 500_000_000:
                        break
            finally:
                stop.set()
                worker.join(timeout=10)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
                save_rows(folder / "ros2.csv", ros)
            if worker.exitcode:
                raise RuntimeError("Direct reader failed to save samples")
            with output.open(newline="") as f:
                rows = csv.reader(f)
                next(rows)
                stream = [tuple(map(int, row)) for row in rows]
            return {"ros2": ros, "stream": stream}, start, end
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a positive number")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=positive, default=300, help="measurement seconds")
    parser.add_argument("--threshold-ms", type=positive, default=100, help="spike threshold")
    parser.add_argument("--body", default="arm_tip")
    parser.add_argument("--host", help="override installed VRPN host")
    args = parser.parse_args()
    import yaml
    config = PACKAGE / "share/motion_capture_tracking/config/cfg.yaml"
    host = args.host or yaml.safe_load(config.read_text())["/motion_capture_tracking"]["ros__parameters"]["hostname"]
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    os.environ["ROS_DOMAIN_ID"] = "93"
    session = time.strftime("mocap-%Y%m%dT%H%M%SZ-", time.gmtime()) + uuid4().hex[:8]
    folder = ROOT / "data/staging" / session
    folder.mkdir(parents=True)
    os.environ["ROS_LOG_DIR"] = str(folder / "ros")
    print(f"Session {session} in {folder}", flush=True)
    metadata = dict(vars(args), host=host, revision=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
    paths, start, end = measure(args, host, folder)
    result = compare(paths, start, end, args.threshold_ms)
    result.update(start_monotonic_ns=start, end_monotonic_ns=end)
    summary = json.dumps(result, indent=2)
    (folder / "summary.json").write_text(summary + "\n")
    print(f"{'Path':8} {'Hz':>7} {'p50 ms':>9} {'p99 ms':>9} {'Max ms':>9} {'Late':>7} {'Long gaps':>10}")
    for name in paths:
        stats = result[name]
        delay = stats["delivery_ms"]
        if delay:
            print(f"{name:8} {stats['hz']:7.1f} {delay['p50']:9.3f} {delay['p99']:9.3f} "
                  f"{delay['max']:9.3f} {delay['spikes']:7} {(stats['gap_ms'] or {}).get('spikes', 0):10}")
    print("Observed bridge gaps (ms)", result["observed_bridge_gap_ms"])
    print("Matched frames and delivery differences", result["paired"])
    print("Full report", folder / "summary.json")
    if not result["paired"]["matched"] or any(
            not result[k]["frames"] or
            result[k]["timestamp_regressions"] or result[k]["negative_delays"]
            for k in paths):
        raise SystemExit("Invalid timing comparison. Check clocks and matching frames.")


if __name__ == "__main__":
    main()
