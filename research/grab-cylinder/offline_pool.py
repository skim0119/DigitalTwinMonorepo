"""Run complete, independent RRT+CEM plans on the twin GPUs, without a rig.

Use 'tune' to measure synchronized waves on each GPU. 'run' takes a JSON
array of cases and fixed per-GPU widths. Results stream to local JSONL.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
from queue import Empty
import shlex
import subprocess
import time
import traceback

import twin_compute as twin


def dumps(obj):
    return json.dumps(obj, allow_nan=False, default=lambda x: x.item())


def scene(case):
    import numpy as np
    import rig
    from goals import Goal

    radius = case["radius"]
    if (radius not in (20, 40, 60) or abs(case["elevation"]) > 90
            or not np.isfinite([case["azimuth"], case["elevation"]]).all()
            or np.shape(case["center"]) != (3,) or not np.isfinite(case["center"]).all()):
        raise ValueError("Expected a finite XYZ center, elevation in ±90° and R20/40/60")
    free = case.get("algorithm") == "rrt_free"
    if free and (case.get("goal") is not None or case.get("sign") not in (-1, 1)):
        raise ValueError("A free search needs a winding and no station or pitch")
    if not free and abs(Goal(*case["goal"]).axial_mm) >= 90:
        raise ValueError("Choose a station inside the 180 mm barrel")
    a, b = np.deg2rad([case["azimuth"], case["elevation"]])
    axis = [np.cos(a)*np.cos(b), np.sin(a)*np.cos(b), np.sin(b)]
    if abs(case["elevation"]) == 90:
        axis = [0., 0., np.sign(b)]
    cfg = dict(cylinder=f"arm_cyl_{radius:g}mm", length_mm=180, simulation_fit="vfp",
               speed=1., target_limit_kgf=rig.POINT_TARGET, slew_kgf_s=rig.POINT_SLEW,
               r20_side_z_mm=-60., r20_tip_offset_mm=8., goals=[] if free else [case["goal"]])
    return cfg, dict(center_mm=case["center"], axis=axis)


def initial_clearance(case):
    """Apply this checkout's route guards to the hanging arm."""
    import numpy as np
    import cylinder_r20
    from plant import LENGTHS, RADII

    cfg, geom = scene(case)
    poses = np.zeros((1, len(LENGTHS), 3))
    poses[0, :, 2] = -np.cumsum(LENGTHS)
    cylinder_r20.check_path(poses, geom, cfg, RADII)


def solve(case):
    import pathway_web
    import rrt

    class Screen(pathway_web.Search):
        def optimize_release(self, baseline):
            if rrt.needs_release(baseline):
                return super().optimize_release(baseline)
            return baseline

    cfg, geom = scene(case)
    goal = case.get("goal")
    planner = Screen if case.get("screen") else pathway_web.Search
    study = planner(cfg, geom, None, goal[0] if goal else case["sign"], goal, lambda _: None)
    try:
        trial = study.search(case.get("algorithm", "rrt_cem"))
    except ValueError as exc:
        if not str(exc).startswith(("RRT found no clear approach", "No clear terminal seed")):
            raise
        return dict(note=str(exc), path_ok=False, success=False, batches=study.log,
                    terminal=study.ref.get("audit", {}).get("hold"))
    p = trial["prediction"]
    pathway_web.motor_table(cfg, trial)
    if not goal:
        valid = []
        for row in study.solutions:
            if row["path_ok"]:
                pathway_web.motor_table(cfg, row)
                valid.append({k: row[k] for k in ("path_kgf", "prediction", "hold_xyz_mm",
                              "hold_motor_kgf", "release", "speed", "profile", "path_ok",
                              "hold", "stop", "differences") if k in row})
        return dict(note=trial["path_note"], path_ok=bool(valid), success=bool(valid),
                    prediction=p, path=trial["path_kgf"], batches=study.log, solutions=valid,
                    terminal=study.ref["audit"]["hold"], references=study.load_refs)
    return dict(note=trial["path_note"], path_ok=trial["path_ok"],
                wider_approach=trial.get("wider_approach", False),
                lateral_hold=trial.get("lateral_hold", False),
                early_counterbend=trial.get("early_counterbend", False),
                aligned_hold=trial.get("aligned_hold", False),
                success=bool(trial["path_ok"] and p["success"]),
                prediction=p, path=trial["path_kgf"], batches=study.log,
                terminal=study.ref["audit"]["hold"], release=trial.get("release_search"))


def lane(device, index, tasks, events):
    """Pin before importing any module that might initialize CUDA."""
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    import warp as wp
    wp.config.enable_backward = False
    import pathway_web  # noqa: F401
    import path_rollout

    twin.warmup()
    events.put((index, None))
    while (case := tasks.get()) is not None:
        # Duplicate benchmark cases must not inherit a previous trajectory.
        path_rollout._worker.__dict__.clear()
        start, cpu = time.monotonic(), time.process_time()
        try:
            result = solve(case)
            row = dict(case=case, result=result, seconds=time.monotonic()-start,
                       cpu_s=time.process_time()-cpu)
            events.put((index, json.loads(dumps(row))))
        except Exception:
            events.put((index, dict(error=traceback.format_exc(), case=case)))
            return


def emit(**row):
    print("POOL " + dumps(row), flush=True)


def telemetry():
    query = ["nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"]
    rows = subprocess.check_output(query, text=True, timeout=8).splitlines()
    return {uuid: (int(load), int(memory)) for uuid, load, memory in
            (line.split(", ") for line in rows)}


def reserve_tail(widths, gpu, remaining, busy):
    """Let the low-latency device drain short queues while a full GPU finishes."""
    if len(widths) != 2 or widths[1-gpu] != 1 or widths[gpu] == 1:
        return False
    active = sum(slot[0] == gpu for slot in busy)
    return remaining <= (active+1)//2


def dispatch(devices, waves):
    ctx = get_context("spawn")
    events = ctx.Queue()
    workers = {}
    tasks = {}

    def receive():
        for slot, proc in workers.items():
            if proc.exitcode is not None:
                raise RuntimeError(f"Planner {slot} exited with {proc.exitcode}")
        slot, row = events.get(timeout=1)
        if row and "error" in row:
            raise RuntimeError(str(row))
        return slot, row

    try:
        for wave in waves:
            widths = wave["widths"]
            waiting = set()
            for gpu, width in enumerate(widths):
                for i in range(width):
                    slot = gpu, i
                    if slot not in workers:
                        tasks[slot] = ctx.Queue()
                        proc = ctx.Process(target=lane, args=(devices[gpu], slot, tasks[slot], events))
                        proc.start()
                        workers[slot] = proc
                        waiting.add(slot)
            while waiting:
                try:
                    waiting.remove(receive()[0])
                except Empty:
                    continue
            # A tuning wave has separate, equal worklists. The sweep uses
            # one shared worklist for all available slots on this host.
            if "repeat" in wave:
                todo = [deque(wave["cases"] * wave["repeat"]) for _ in widths]
            else:
                todo = [deque(wave["cases"])] * len(widths)
            busy = set()
            counts = [0]*len(widths)
            samples = [[] for _ in widths]

            def feed(slot):
                queue = todo[slot[0]]
                if "repeat" not in wave and reserve_tail(widths, slot[0], len(queue), busy):
                    return
                if queue:
                    tasks[slot].put(queue.popleft())
                    busy.add(slot)

            emit(event="start", widths=widths)
            start = tick = time.monotonic()
            # Even a short tail should reach both devices before filling
            # additional slots on the more heavily shared GPU.
            for slot in sorted(workers, key=lambda pair: pair[1]):
                if slot[1] < widths[slot[0]]:
                    feed(slot)
            while busy:
                if time.monotonic() >= tick:
                    stats = telemetry()
                    for gpu in {slot[0] for slot in busy}:
                        samples[gpu].append(stats[devices[gpu]])
                    tick = time.monotonic()+1
                try:
                    slot, row = receive()
                except Empty:
                    continue
                elapsed = time.monotonic()-start
                gpu, i = slot
                counts[gpu] += 1
                busy.remove(slot)
                feed(slot)
                emit(event="plan", gpu=gpu, lane=i, n=widths[gpu], elapsed=elapsed, **row)
                if not any(s[0] == gpu for s in busy):
                    load, mem = zip(*samples[gpu])
                    emit(event="summary", gpu=gpu, n=widths[gpu], seconds=elapsed,
                         jobs=counts[gpu], per_hour=3600*counts[gpu]/elapsed,
                         utilization=sum(load)/len(load), peak_mib=max(mem))
    finally:
        for queue in tasks.values():
            queue.put(None)
        for proc in workers.values():
            proc.join(timeout=4)
            if proc.is_alive():
                proc.terminate()


def serve(request):
    devices = os.environ["POOL_DEVICES"].split(",")
    if request.get("devices") and devices != request["devices"]:
        raise ValueError("GPU order changed since calibration. Retune this host.")
    if len(devices) != len(request["waves"][0]["widths"]):
        raise ValueError("Supply one width per GPU in nvidia-smi order")
    twin.worker(dict(shared=request["shared"], fits=request["fits"], request=None), None)
    twin.warmup()
    emit(event="ready", devices=devices, version=os.environ["PLANNER_VERSION"])
    dispatch(devices, request["waves"])
    emit(event="done")


# A separate, short-lived container leaves the interactive planner alone.
# Reuse its checked source installer, read-only mounts and offline image.
BOOT = """
import sys, json
namespace = {"__name__": "bootstrap"}
exec(json.loads(sys.stdin.buffer.readline()), namespace)
namespace["install"](sys.stdin.buffer.readline().rstrip(b"\\n"))
import offline_pool
offline_pool.serve(json.loads(sys.stdin.buffer.readline()))
"""
LAUNCH = """
set -eu
viewer=$(docker ps --filter label=com.docker.compose.service=twin \\
    --format '{{if not (.Label "spirob.planner.owner")}}{{.ID}}{{end}}' | awk 'NF')
test "$(printf '%s\\n' "$viewer" | grep -c .)" = 1
image=$(docker inspect -f '{{.Image}}' "$viewer")
devices=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | paste -sd, -)
exec docker run --rm -i --name "spirob-offline-$(id -u)" --network none --read-only \\
  --cap-drop ALL --user "$(id -u):$(id -g)" --tmpfs /tmp:exec,size=2g -e HOME=/tmp \\
  --label "spirob.planner.owner=$(id -u)" --volumes-from "${viewer}:ro" \\
  --gpus all -e POOL_DEVICES="$devices" -e PLANNER_VERSION="$version" \\
  -e SPIROB_PLANNER_DEVICE=cuda:0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \\
  -e MKL_NUM_THREADS=1 --entrypoint python "$image" -Bu -c "$boot"
"""


def remote(host, waves, output, devices=None):
    import preview
    twin.check_host(host)
    extra = ["offline_pool.py", "pathway.py", "pathway_web.py", "rrt.py", "free_grasp.py"]
    files = {"research/grab-cylinder/"+f: (twin.HERE/f).read_text()
             for f in twin.SOURCES + extra}
    files.update({f: (twin.ROOT/f).read_text() for f in twin.SOLVER})
    import plant
    for path in (plant.TRANSMISSION, plant.PROFILE):
        if path.is_file():
            files[str(path.relative_to(twin.ROOT))] = path.read_text()
    bundle = json.dumps(dict(files=files), sort_keys=True)
    version = sha256(bundle.encode()).hexdigest()
    request = dict(shared=twin.fingerprints(), fits=preview.fits(), waves=waves, devices=devices)
    command = f"version={version}\nboot={shlex.quote(BOOT)}\n"+LAUNCH
    ssh = ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10",
           "-oStrictHostKeyChecking=yes", "-oClearAllForwardings=yes", "-oForwardAgent=no",
           "-oServerAliveInterval=10", "-oServerAliveCountMax=3", host, command]
    done = False
    with (output / (host+".jsonl")).open("x") as log, \
            subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        print(dumps(dict(event="request", version=version, **request)), file=log, flush=True)
        print(dumps(files["research/grab-cylinder/worker_service.py"]), bundle,
              dumps(request), sep="\n", file=proc.stdin)
        proc.stdin.close()
        for line in proc.stdout:
            if not line.startswith("POOL "):
                continue
            data = json.loads(line[5:])
            print(line[5:].rstrip(), file=log, flush=True)
            if data["event"] == "plan":
                print(host, data["gpu"], data["n"], data["case"]["id"],
                      round(data["seconds"], 2), data["result"]["note"], flush=True)
            else:
                print(host, data, flush=True)
            done = data["event"] == "done"
        if proc.wait() or not done:
            raise RuntimeError(f"Incomplete offline run on {host}")


def tune(widths, gpus, screen=True):
    cases = [
        dict(id="horizontal", radius=20, center=[0, 53, -135], azimuth=0,
             elevation=0, goal=[1, 0, 90]),
        dict(id="upright", radius=20, center=[56, 0, -138], azimuth=0,
             elevation=90, goal=[-1, 0, 90]),
    ]
    # Some installations reserve a larger exclusion area around the mount.
    # Keep both calibration poses feasible from the initial straight arm.
    try:
        initial_clearance(cases[1])
    except ValueError:
        cases[1]["center"] = [71, 0, -138]
    for case in cases:
        initial_clearance(case)
        case["screen"] = screen
    return [dict(widths=[n]*gpus, cases=cases, repeat=max(2, (n+1)//2)) for n in widths]


def select(events):
    """Only compare complete waves solving the same problems reproducibly."""
    from collections import Counter

    reference = {}
    rates = {}
    if not events or events[-1]["event"] != "done":
        raise ValueError("Incomplete tuning run")
    request = events[0]
    waves = iter(request["waves"])
    waiting = set()
    for entry in events[1:]:
        if entry["event"] == "ready":
            if entry["version"] != request["version"]:
                raise ValueError("Worker version mismatch")
            devices = entry["devices"]
            rates = {gpu: {} for gpu in range(len(devices))}
        elif entry["event"] == "start":
            wave = next(waves)
            if waiting or wave["widths"] != entry["widths"]:
                raise ValueError("Incomplete wave")
            expected = Counter(dumps(case) for case in wave["cases"] * wave["repeat"])
            waiting = set(rates)
            counts = {gpu: Counter() for gpu in waiting}
        elif entry["event"] == "plan":
            gpu = entry["gpu"]
            key = dumps(entry["case"])
            counts[gpu][key] += 1
            result = entry["result"]
            if not result.get("path") or not result.get("batches") or entry["n"] != wave["widths"][gpu]:
                raise ValueError("Calibration requires complete searches")
            signature = result["path"], result["prediction"], result["path_ok"]
            if reference.setdefault((gpu, key), signature) != signature:
                raise ValueError(f"Nonrepeatable plan on GPU {gpu} for {key}")
        elif entry["event"] == "summary":
            gpu, n = entry["gpu"], entry["n"]
            if (counts[gpu] != expected or entry["jobs"] != sum(expected.values())
                    or n != wave["widths"][gpu]):
                raise ValueError("Inconsistent work per GPU")
            waiting.remove(gpu)
            rate = rates[gpu].setdefault(n, [0, 0.])
            rate[0] += entry["jobs"]
            rate[1] += entry["seconds"]
    if waiting or next(waves, None) or not rates:
        raise ValueError("Missing benchmark results")
    return [max(table, key=lambda n: (table[n][0]/table[n][1], -n))
            for table in rates.values()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?")
    pool = parser.add_mutually_exclusive_group()
    pool.add_argument("--host", action="append", help="HOST:N0,N1 or HOST for tuning")
    pool.add_argument("--tuned", type=Path, help="Use the winning widths and GPU order from a tuning folder")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tune", nargs="+", type=int)
    parser.add_argument("--full-release", action="store_true",
                        help="Run release optimization on every calibration search, including misses")
    mode.add_argument("--run", type=Path)
    mode.add_argument("--select", type=Path, nargs="+", help="Check tuning logs and report widths")
    parser.add_argument("--gpus", type=int, default=2)
    args = parser.parse_args()
    if args.select:
        for path in args.select:
            events = [json.loads(line) for line in path.read_text().splitlines()]
            for item in events:
                if item["event"] == "summary":
                    print(f"{path.stem} GPU {item['gpu']} N={item['n']:2} "
                          f"{item['per_hour']:.2f}/h {item['utilization']:.0f}% "
                          f"{item['peak_mib']} MiB")
            print(f"--host {path.stem}:" + ",".join(map(str, select(events))))
        return
    devices = {}
    if args.tuned:
        if not args.run:
            parser.error("--tuned requires --run")
        args.host = []
        for path in sorted(args.tuned.glob("*.jsonl")):
            events = [json.loads(line) for line in path.read_text().splitlines()]
            widths = select(events)
            devices[path.stem] = next(e["devices"] for e in events if e["event"] == "ready")
            args.host.append(path.stem+":"+",".join(map(str, widths)))
    if not args.host:
        parser.error("Provide at least one --host or a complete --tuned folder")
    if not args.folder or not args.folder.isidentifier():
        parser.error("Use a new session name containing letters, digits and underscores")
    if args.gpus < 1:
        parser.error("Choose a positive GPU count")
    output = twin.ROOT/"data/grasp-planner/analysis"/args.folder
    hosts = {}
    for spec in args.host:
        host, _, values = spec.partition(":")
        twin.check_host(host)
        if host in hosts or bool(values) != bool(args.run):
            parser.error("Specify unique hosts and provide fixed widths only for --run")
        widths = [int(s) for s in values.split(",")] if values else args.tune
        if not all(1 <= n <= 16 for n in widths):
            parser.error("Use 1 to 16 planners per GPU")
        hosts[host] = widths
    cases = json.loads(args.run.read_text()) if args.run else None
    if args.run:
        if not isinstance(cases, list) or len(cases) < len(hosts):
            parser.error("Provide a JSON array with at least one case per host")
        if len(set(c["id"] for c in cases)) != len(cases):
            parser.error("Choose unique case IDs")
        for case in cases:
            scene(case)
            if case.get("algorithm", "rrt_cem") not in ("rrt_cem", "rrt_coverage", "rrt_free"):
                parser.error("Choose rrt_cem, rrt_coverage or rrt_free")
    output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(len(hosts)) as pool:
        jobs = []
        for i, (host, widths) in enumerate(hosts.items()):
            waves = (tune(widths, args.gpus, not args.full_release) if args.tune else
                     [dict(widths=widths, cases=cases[i::len(hosts)])])
            jobs.append(pool.submit(remote, host, waves, output, devices.get(host)))
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
