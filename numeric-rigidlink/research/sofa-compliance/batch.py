import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def call(args):
    path = "build/" + "_".join(map(str, args)) + ".log"
    with open(path, "w") as stream:
        result = subprocess.run(
            [sys.executable, "run.py", *map(str, args)],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    print(args, result.returncode, flush=True)
    return result.returncode


methods = ["passive", "ei", "fast"]
jobs = [
    (job, i, 12, 1, m)
    for i in range(6)
    for job in ("fixed", "relative")
    if not (job == "relative" and i == 1)
    for m in methods
]
jobs.extend(("relative", 0, n, s, m) for n, s in [(18, 1), (12, 2)] for m in methods)
with ThreadPoolExecutor(6) as pool:
    calibration = [
        ("free", 0, 12, 1),
        ("free", 2, 12, 1),
        ("free", 0, 18, 1),
        ("free", 0, 12, 2),
    ]
    if sum(pool.map(call, calibration)):
        raise RuntimeError("Calibration failed")
    failures = sum(pool.map(call, jobs))
    if failures:
        raise RuntimeError(f"{failures} failed runs")
