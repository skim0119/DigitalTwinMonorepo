"""Laptop only. The server supplies the two protocol modules via scp."""

import json
import time
from pathlib import Path
from contextlib import contextmanager, ExitStack
import tempfile
import numpy as np
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent


def connect():
    token = dotenv_values(ROOT / ".env", interpolate=False).get("LOIHI_TOKEN")
    if not token:
        raise SystemExit("Set LOIHI_TOKEN in deployment_loihi/.env first.")
    from loihi_client import LoihiClient

    return LoihiClient("127.0.0.1", token=token)


@contextmanager
def session(brain, network):
    """Clean up only the session we started. Leave the server available."""
    with ExitStack() as stack:
        stack.callback(brain.close)
        brain.load_network(network)
        brain.initialize()
        name = brain.start_logging(level=3)
        stack.callback(brain.stop_logging)
        info = brain.start()
        stack.callback(brain.stop)
        if (info["inputs"], info["outputs"]) != (6, 6):
            raise ValueError("Expected six inputs and six outputs")
        yield name


def stream(brain, network, count, request, apply, folder, pace=True):
    times = []
    last = None
    with session(brain, network) as log:
        print("Server recording", log, flush=True)
        with (folder / "steps.jsonl").open("x") as out:
            for i in range(count):
                values = list(map(float, request(i)))
                start = time.monotonic()
                result = brain.step(values, sequence=i, timeout_ms=100)
                ms = 1000 * (time.monotonic() - start)
                times.append(ms)
                row = dict(result._asdict(), input_N=values, round_trip_ms=ms)
                print(json.dumps(row, allow_nan=False), file=out)
                if last is not None and result.network_tick != last + 1:
                    raise RuntimeError("Unexpected network tick increment")
                last = result.network_tick
                apply(i, result)
                if pace:
                    time.sleep(max(0.0, start + 0.01 - time.monotonic()))
    stats = dict(
        network=network,
        recording=log,
        steps=count,
        median_ms=float(np.median(times)),
        p99_ms=float(np.percentile(times, 99)),
        max_ms=max(times),
        over_10ms=int(sum(t > 10 for t in times)),
    )
    (folder / "summary.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    return stats


def directory():
    dest = ROOT.parents[2] / "data/adaptive-compliance/working/live"
    dest.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(dir=dest, prefix="trial-"))
    print("Local results", folder, flush=True)
    return folder
