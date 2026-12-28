"""Run the browser planners offline against a saved [configuration, geometry] pair."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from pathway_web import OFFLINE_ALGORITHMS, Search
from rrt import action_cost


def benchmark(cfg, geom, goal, algorithm, host=None, blocks=False):
    study = Search(dict(cfg, goals=[goal]), geom, host, goal[0], goal, print)
    study.block_only = blocks
    begin = perf_counter()
    trial = study.search(algorithm)
    elapsed = perf_counter()-begin
    p = trial["prediction"]
    return dict(algorithm=algorithm, goal=goal, elapsed_s=elapsed, batches=study.log,
                checkpoints="knots" if study.knot_cache else "blocks",
                path_ok=trial["path_ok"], note=trial["path_note"], success=p["success"],
                wrapped=p["wrapped"], matched=p["matched"], admissible=p["admissible"],
                ready=p["rest"]["ready"], turn=p["turn"], axial_mm=p["axial_mm"],
                angle_deg=p["angle_deg"], terminal_rms_mm=trial["terminal_rms_mm"],
                action_kgf=action_cost(np.asarray(trial["path_kgf"])[:trial["profile"]["release"]]),
                release_search=trial.get("release_search"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--algorithm", choices=[k for k, (_, solve) in OFFLINE_ALGORITHMS.items()
                                                if solve is not None], required=True)
    parser.add_argument("--goal", type=int, default=0)
    parser.add_argument("--host", action="append")
    parser.add_argument("--blocks", action="store_true",
                        help="Use fixed-size checkpoints to measure the effect of knot reuse")
    args = parser.parse_args()
    cfg, geom = json.loads(args.scene.read_text())
    if args.output.exists():
        parser.error("Choose a new output file")
    result = benchmark(cfg, geom, cfg["goals"][args.goal], args.algorithm, args.host, args.blocks)
    result.update(scene=str(args.scene), hosts=args.host or ["local"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False, default=lambda v: v.item())
    print(result["note"], result["elapsed_s"])
