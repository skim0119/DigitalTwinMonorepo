"""Time complete discovery, including preload, scoring and both friction checks."""

import argparse
import hashlib
import json
import os
from time import perf_counter
from unittest.mock import patch

import numpy as np
import warp as wp

import goals
import preview


def run(width, shard, optimize):
    cfg = dict(cylinder="arm_cyl_20mm", length_mm=180, speed=1.0)
    geom = dict(center_mm=[42.76, 51.56, -87.93], axis=[0.906307787, -0.422618262, 0.0])
    rejected = {}
    traces = []
    original = goals.observe_trace

    def record(arm, f, stride, p, n):
        result = original(arm, f, stride, p, n)
        digest = hashlib.sha256()
        for key in ("poses", "normal_n", "contact", "turn_deg"):
            digest.update(np.ascontiguousarray(result[key]).view(np.uint8))
        traces.append(digest.hexdigest())
        return result

    with (
        patch.dict(os.environ, SPIROB_BATCH_SIZE=str(width)),
        patch.object(goals, "observe_trace", record),
    ):
        start = perf_counter()
        if optimize:
            import trajectory

            result = trajectory.search(
                cfg, geom, None, 1, shard=shard, generations=1, population=16
            )
            trials = result["trials"]
        else:
            trials = preview.discover(
                cfg, geom, None, 1, shard=shard, rejected=rejected
            )
        seconds = perf_counter() - start
    print(
        json.dumps(
            dict(
                width=width,
                seconds=seconds,
                selected=len(trials),
                traces=len(traces),
                rejected=rejected,
            )
        ),
        flush=True,
    )
    if not trials or any("simulation errors" in reason for reason in rejected):
        raise RuntimeError("Discovery failed")
    return (
        seconds,
        traces,
        json.dumps([rejected, trials], sort_keys=True, allow_nan=False),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--optimize", action="store_true")
    args = parser.parse_args()
    if args.shards < 1 or args.width < 2:
        parser.error("Use a positive shard count and a batch width of at least two")
    os.environ["SPIROB_PLANNER_DEVICE"] = "cuda:0"
    wp.config.enable_backward = False
    wp.init()
    shard = (0, args.shards) if args.shards > 1 else None
    # Compile before timing. Both runs start from a new preloaded arm.
    warm = preview.preload(
        preview.scene(
            dict(cylinder="arm_cyl_20mm", length_mm=180),
            dict(center_mm=[42.76, 51.56, -87.93], axis=[0.0, 1.0, 0.0]),
        )
    )
    warm.predict_many([np.zeros((32, 6))] * args.width)
    batch = run(args.width, shard, args.optimize)
    serial = run(1, shard, args.optimize)
    print(
        "speedup",
        serial[0] / batch[0],
        "identical traces",
        serial[1] == batch[1],
        "identical plans",
        serial[2] == batch[2],
        flush=True,
    )
    if serial[1:] != batch[1:]:
        raise RuntimeError("Serial and batched results differ")


if __name__ == "__main__":
    main()
