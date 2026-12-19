"""Supervised hardware only. No motion on import. See README before use."""
import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-revision", required=True)
    parser.add_argument("--live", required=True, action="store_true")
    args = parser.parse_args()
    rev = args.verified_revision
    if not re.fullmatch("[0-9a-f]{40}", rev):
        parser.error("Expected full verified main revision")
    from local_stream import bridge
    from lap_metrics import audit
    from phase_memory import PhaseMemory
    session = bridge.directory()
    manifest = session / "series15.txt"
    state = "zero"
    for block in range(5):
        before = PhaseMemory(3, state).w
        folder = session / f"trial-{block + 1:02d}"
        folder.mkdir()
        bridge.relay("adaptive", rev, folder, True, 3, state, copy=True, rigid_tip=False)
        path, = folder.glob("adaptive*.jsonl")
        report = audit(path)
        if not report["complete_and_valid"] or len(report["laps"]) != 3:
            raise RuntimeError("Invalid recording")
        with path.open() as stream:
            data = [r for r in map(json.loads, stream) if r.get("neural") or r["kind"] == "phase_checkpoint"]
        rows = [r["neural"] for r in data if r.get("neural")]
        pred = np.asarray([r["prediction_N"] for r in rows])
        weights = [w for r in rows for t, j, w in r["commits"] if t < 2400]
        if not np.isfinite(pred).all() or not pred.any() or not np.array_equal(weights, np.rint(before)):
            raise RuntimeError("Bad predictor or carryover")
        state, = [r["state"] for r in data if r["kind"] == "phase_checkpoint"]
        PhaseMemory(3, state)
        with manifest.open("x" if block == 0 else "a") as f:
            print(folder.name, file=f)
        print("Validated block", block + 1, report["final_kgf"], flush=True)

if __name__ == "__main__":
    main()
