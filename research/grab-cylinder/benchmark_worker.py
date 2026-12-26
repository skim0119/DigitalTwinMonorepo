"""Compare complete offline Plan this goal responses across worker versions."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from test_trajectory import fixture
from target import ROOT
import twin_compute

# Full /plan response on kole at 1da7033, with only plan_id removed.
REFERENCE = "92f09170f2c5857b9d41b934fa26846463585590689ab7aa374d0904d6569520"


def timed(label, function):
    start = perf_counter()
    value = function()
    print(f"{label}: {perf_counter() - start:.3f} s", flush=True)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="kole")
    parser.add_argument(
        "--reference", type=Path, help="Compare to a saved JSON response"
    )
    parser.add_argument(
        "--save", action="store_true", help="Create a new reference and exit"
    )
    parser.add_argument(
        "--interleave",
        action="store_true",
        help="Change the cylinder and winding between requests",
    )
    parser.add_argument(
        "--compare-gpus",
        action="store_true",
        help="Warm both devices, then time the same goal on one and two GPUs",
    )
    parser.add_argument(
        "--compare-hosts", nargs="+", metavar="HOST",
        help="Compare the primary --host with a pool including these additional machines",
    )
    args = parser.parse_args()
    if args.compare_gpus and (args.save or args.interleave or args.compare_hosts):
        parser.error("--compare-gpus runs a separate comparison")
    if args.compare_hosts and (args.save or args.interleave):
        parser.error("--compare-hosts runs a separate comparison")
    if args.save and args.reference is None:
        args.reference = ROOT / "data/grab-cylinder/worker-reference.json"
    if args.save and args.reference.exists():
        parser.error("Reference already exists. Choose another --reference path.")
    expected = REFERENCE
    if not args.save and args.reference:
        expected = sha256(args.reference.read_bytes()).hexdigest()
    planner, body = fixture()
    body.update(
        server=[args.host], optimize=False, auto=False, fit="vfp", goals=[[-1, 0, 90]]
    )

    def plan():
        result = planner.dispatch("/plan", body)
        result.pop("plan_id")
        if "shards" in result:
            parts = result.pop("shards")
            print("Route groups:", [p["server"] for p in parts], flush=True)
            if any(p["error"] for p in parts) or {p["server"] for p in parts} != set(body["server"]):
                raise RuntimeError("Not all requested hosts completed their work")
            # Keep every simulated quantity. Strip only machine attribution.
            result["compute"] = args.host
            for trial in result["trials"]:
                trial.pop("compute")
        if not result["trials"] or any(
            "simulation errors" in k for k in result["rejected"]
        ):
            raise RuntimeError("Invalid benchmark result")
        encoded = json.dumps(result, sort_keys=True, allow_nan=False)
        print(
            len(result["trials"]),
            "plans",
            result["rejected"],
            sha256(encoded.encode()).hexdigest(),
            flush=True,
        )
        return encoded

    timed("Test", lambda: planner.dispatch("/twin", dict(server=args.host)))
    if args.compare_hosts:
        hosts = [args.host, *args.compare_hosts]
        for host in args.compare_hosts:
            twin_compute.check_host(host)
            print(host, planner.dispatch("/twin", dict(server=host)))
        body["server"] = hosts
        warm = timed("Pool warm-up", plan)
        body["server"] = [args.host]
        single = timed("Primary only", plan)
        if sha256(single.encode()).hexdigest() != expected:
            raise RuntimeError("Primary result differs from reference")
        body["server"] = hosts
        pooled = timed("All machines", plan)
        if pooled != single or warm != single:
            raise RuntimeError("Pooled results differ from the primary")
        print("Identical responses excluding plan UUID and machine attribution")
        return
    if args.compare_gpus:
        def measure(count, label):
            events = []
            with (
                patch.dict(os.environ, SPIROB_PLANNER_GPUS=count),
                patch.object(planner, "update_progress", events.append),
            ):
                result = timed(label, plan)
            if any("Loading planner on" in event for event in events):
                raise RuntimeError("Worker restarted during comparison. Retry on a warm worker.")
            used = [e for e in events if "Second GPU completed" in e]
            if bool(used) != (count == "2"):
                raise RuntimeError(f"Requested {count} GPU(s), but device use did not match")
            if used:
                print(used[-1], flush=True)
            return result

        warm = measure("2", "Warm-up")
        if sha256(warm.encode()).hexdigest() != expected:
            raise RuntimeError("Warm-up differs from reference")
        for count in ("1", "2"):
            result = measure(count, f"GPU count {count}")
            if result != warm:
                raise RuntimeError(f"GPU count {count} differs from reference")
        print("Identical responses excluding plan UUID")
        return
    first = timed("First goal", plan)
    if args.save:
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        with args.reference.open("x") as f:
            f.write(first)
        return
    if sha256(first.encode()).hexdigest() != expected:
        raise RuntimeError("First goal differs from reference")
    if args.interleave:
        alternate = twin_compute.compute(
            args.host,
            "discover",
            dict(cylinder="arm_cyl_20mm", length_mm=180, speed=1, simulation_fit="vfp"),
            dict(
                center_mm=[42.76, 51.56, -87.93], axis=[0.906307787, -0.422618262, 0.0]
            ),
            2,
            print,
            goal=[1, 10, 105],
            shard=[0, 12],
        )
        if not alternate["trials"]:
            raise RuntimeError("Alternate scene returned no plans")
        print("Alternate scene:", len(alternate["trials"]), "plans", flush=True)
    repeat = timed("Warm goal", plan)
    if repeat != first:
        raise RuntimeError("Repeat differs from reference")
    print("Identical responses excluding plan UUID")


if __name__ == "__main__":
    main()
