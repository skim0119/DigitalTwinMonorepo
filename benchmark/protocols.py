"""Measure simultaneous NatNet and VRPN rigid-body update gaps on the Pi."""
import argparse
from contextlib import ExitStack
import csv
import json
import multiprocessing as mp
import subprocess
import time
from uuid import uuid4

from mocap import ROOT, PACKAGE, collect, positive, publisher
from timing import distribution


def summarize(rows, start, end):
    samples = [r for r in rows if start <= r[0] < end]
    result = dict(frames=len(samples), hz=len(samples)*1e9/(end-start),
                  trailing_ms=(end-(samples[-1][0] if samples else start))/1e6)
    for label, column in [('receive', 0), ('bridge', 1)]:
        gaps = [b[column]-a[column] for a, b in zip(rows, rows[1:])
                if start <= b[0] < end]
        stats = distribution([g/1e6 for g in gaps], 100)
        if stats:
            del stats["spikes"]  # distribution normally includes equality
            stats["over_100_ms"] = sum(g > 100_000_000 for g in gaps)
            stats["intervals"] = len(gaps)
        result[label + "_gap_ms"] = stats
    return result


def measure(folder, args, host, interface):
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    readers = {}
    with ExitStack() as stack:
        try:
            for name, ip in (("vrpn", None), ("natnet", interface)):
                sock, source = stack.enter_context(publisher(host, natnet_interface=ip))
                ready = ctx.Event()
                worker = ctx.Process(target=collect, args=(
                    sock, args.body, ready, stop, folder / f"{name}.csv"))
                worker.start()
                readers[name] = (source, worker, ready)
            deadline = time.monotonic() + 20
            start = None
            while True:
                for name, (source, worker, _) in readers.items():
                    if source.poll() is not None or not worker.is_alive():
                        raise RuntimeError(f"{name} receiver exited")
                if start is None:
                    missing = [k for k, (_, _, flag) in readers.items() if not flag.is_set()]
                    if not missing:
                        start = time.monotonic_ns() + 3_000_000_000
                        end = start + int(args.duration * 1e9)
                        print(f"Both receiving {args.body}. Warming up 3 s then measuring {args.duration:g} s.", flush=True)
                    elif time.monotonic() > deadline:
                        raise RuntimeError(f"No valid {args.body} from {missing}")
                elif time.monotonic_ns() >= end + 500_000_000:
                    break
                time.sleep(.05)
        finally:
            stop.set()
            for _, worker, _ in readers.values():
                worker.join(10)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
    result = dict(start_monotonic_ns=start, end_monotonic_ns=end)
    for name, (_, worker, _) in readers.items():
        if worker.exitcode:
            raise RuntimeError(f"{name} could not save samples")
        with (folder / f"{name}.csv").open() as f:
            reader = csv.reader(f)
            next(reader)
            result[name] = summarize([tuple(map(int, r)) for r in reader], start, end)
    return result


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=positive, default=300)
    parser.add_argument("--body", default="arm_tip")
    args = parser.parse_args()
    config = PACKAGE / "share/motion_capture_tracking/config"
    params = yaml.safe_load((config / "natnet.yaml").read_text())["/spirob_natnet"]["ros__parameters"]
    host, interface = params["hostname"], params["interface_ip"]
    session = time.strftime("protocols-%Y%m%dT%H%M%SZ-", time.gmtime()) + uuid4().hex[:8]
    folder = ROOT / "data/staging" / session
    folder.mkdir(parents=True)
    print(f"Session {session}", flush=True)
    metadata = dict(vars(args), host=host, interface_ip=interface, revision=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    (folder / "settings.json").write_text(json.dumps(metadata, indent=2))
    result = measure(folder, args, host, interface)
    summary = json.dumps(result, indent=2)
    (folder / "summary.json").write_text(summary)
    print(summary)
    if any(not result[k]["receive_gap_ms"] for k in ("natnet", "vrpn")):
        raise SystemExit("Incomplete comparison. Check tracking and streaming.")


if __name__ == "__main__":
    main()
