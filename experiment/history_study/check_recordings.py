"""Offline checks of the study design, episode boundaries and raw data."""

import json
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from recordings import read, trials

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiment.history_transfer import (
    BLOCKS,
    CONDITIONS,
    BASE,
    Guard,
    schedule,
    validate,
)  # noqa: E402


def assert_design():
    for seq in (*BLOCKS, *zip(*BLOCKS)):
        assert sorted(seq) == sorted(CONDITIONS)
    assert sorted((a, b) for row in BLOCKS for a, b in zip(row, row[1:])) == sorted(
        permutations(CONDITIONS, 2)
    )
    for first in range(1, 5):
        steps = schedule(first)
        validate(steps)
        assert np.isclose(sum(t for _, t, _ in steps), 24 + (5 - first) * 98)
    for bad in ([0.34] + [0.1] * 5, [0.2] * 3 + [0.1] * 3, [np.nan] * 6):
        try:
            validate([("bad", 1.0, np.array(bad)), ("final", 5.0, BASE)])
        except ValueError:
            continue
        raise AssertionError("Invalid commands passed validation")


def verify_log(path):
    recover = "recover" in path.name
    start = int(path.name.split("-")[2])
    expected = schedule(start, recover)
    validate(expected)
    guard = Guard()
    final = []
    names = []
    expected_abort = start == 1 and not recover
    gap = 0.0
    with path.open() as stream:
        for line in stream:
            x = json.loads(line)
            if x["kind"] == "schedule":
                assert x["steps"] == [[p, t, a.tolist()] for p, t, a in expected]
                guard.qualified = True
            if x["kind"] == "arm_poses":
                guard.update(x, x["received_monotonic_s"])
            if x["kind"] == "sample":
                name = x["sequence_phase"]
                if not names or names[-1] != name:
                    names.append(name)
                load = np.array(x["load"])
                assert (
                    np.isfinite(load).all()
                    and load.min() >= -0.15
                    and load.max() < 0.75
                )
                gap = max(gap, x["received_monotonic_s"] - guard.fresh)
                if name == "final":
                    final.append(x)
    assert guard.qualified
    assert names == [s[0] for s in expected][: len(names)]
    if expected_abort:
        assert x["kind"] == "abort" and x["reason"] == "Stale markers"
        assert x["t"] - guard.fresh > 0.235 and names[-1] == "b2_LY_down"
    else:
        assert x["kind"] == "complete" and len(names) == len(expected)
        assert all(v[2] == 0 for v in final[-1]["motor_status"])
        assert (
            max(
                max(abs(np.array(e["load"]) - BASE))
                for e in final
                if e["t"] >= final[-1]["t"] - 1.95
            )
            <= 0.035
        )
    print(
        path.name,
        len(names),
        "phases",
        guard.n,
        "fresh frames",
        x["kind"],
        "max marker age at sample",
        round(gap, 4),
    )
    if not recover:
        d = read(path)
        full = list(trials(d))
        assert len(full) == (7 if start == 1 else 12)
        for a in full:
            assert (
                d.phase[a.j] == a.key + "_observe"
                and d.phase[a.j + 1] == a.key + "_rise"
            )
            assert a.t.min() > 0 and a.t.max() <= 13.7 and a.t.max() >= 13.7 - 0.235


if __name__ == "__main__":
    assert_design()
    files = sorted(Path("raw").glob("transfer-*.jsonl"))
    assert len(files) == 3
    for file in files:
        verify_log(file)
