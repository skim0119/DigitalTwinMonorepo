"""Run only simulation requests locally or in a disposable SSH twin worker."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import threading
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = """
twin_compute.py preview.py trajectory.py mpc.py rig_plan.py cylinder_r20.py
rig.py batch.py goals.py opposite.py plant.py policy.py target.py task.py
""".split()
SOLVER = ["numeric-rigidlink/"+name for name in """
simulation.py environment.py scene.py solvers/vfp.py solvers/newton_vfp.py
solvers/vfp_material.py solvers/cylinder_contact.py spirob/config.py configs/newton-vfp.json
""".split()]
SHARED = SOLVER + """
numeric-rigidlink/assets/taper_arm_geometry_joint.csv
numeric-rigidlink/configs/vfp.json data/digital-twin/models/vfp.bin
digital-twin/settings.json experiment-runner/experiment_runner/config.ini pins.json
""".split()


def fingerprints():
    return {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in SHARED}


def simulate(operation, cfg, geom, workers, progress, **options):
    import mpc
    import preview
    import trajectory

    if operation == "mpc":
        return mpc.compare(
            cfg,
            geom,
            options["trial"],
            workers,
            seed=options["seed"],
            indices=mpc.LAYOUTS[options["markers"]],
            progress=progress,
        )
    if operation == "refine":
        trial = options["trial"]
        result = trajectory.search(
            cfg, geom, trial["goal"], workers, selected_trial=trial,
            generations=4, population=32, progress=progress,
        )
        refined = result["trials"][0]
        return dict(trial=refined)
    args = cfg, geom, options["goal"], workers
    shard = options.get("shard")
    if operation == "optimize":
        return trajectory.search(*args, shard=shard, progress=progress)
    if operation == "discover":
        rejected = {}
        trials = preview.discover(*args, shard=shard, rejected=rejected)
        return dict(trials=trials, speed=cfg["speed"], rejected=rejected)
    raise ValueError("Unknown simulation request")


# The installed image supplies Python, the numerical solver and deployed fit.
# All request files, including optional fit overlays, exist only in tmpfs.
BOOT = """
import json, sys, runpy, shutil, warp as wp
wp.config.enable_backward=False
from pathlib import Path
root = Path('/tmp/study')
root.mkdir()
shutil.copytree('/repo/numeric-rigidlink',root/'numeric-rigidlink',
    ignore=shutil.ignore_patterns('research','__pycache__','.venv','.git','output'), symlinks=True)
for name in ('digital-twin', 'experiment-runner', 'pins.json'):
    (root/name).symlink_to(Path('/repo')/name)
(root/'data').mkdir()
(root/'data/digital-twin').symlink_to('/repo/data/digital-twin')
for name, content in json.loads(sys.stdin.readline()).items():
    path = root/name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
sys.path.insert(0, str(root/'research/grab-cylinder'))
runpy.run_module('twin_compute', run_name='__main__')
"""
COMMAND = """
image=$(docker inspect -f '{{.Image}}' digital-twin-twin-1) || exit 1
exec docker run --rm -i --network none --read-only --cap-drop ALL \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:exec,size=512m -e HOME=/tmp \
  --gpus device=1 -e SPIROB_PLANNER_DEVICE=cuda:0 -e OPENBLAS_NUM_THREADS=1 --volumes-from digital-twin-twin-1:ro \
  --entrypoint python "$image" -Bu -c """ + shlex.quote(BOOT)


def check_host(host):
    if not isinstance(host, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_.-]{0,252}", host
    ):
        raise ValueError("Enter an SSH alias, hostname or IPv4 address.")


def remote(host, request=None, progress=lambda message: None):
    import plant
    import preview

    check_host(host)
    files = {
        str((HERE / name).relative_to(ROOT)): (HERE / name).read_text()
        for name in SOURCES
    }
    files.update({name:(ROOT/name).read_text() for name in SOLVER})
    # Validate the frozen calibration before including it in the worker.
    fits = preview.fits()
    for fit in fits:
        plant.parameters(fit)
    for path in (plant.TRANSMISSION, plant.PROFILE):
        if path.is_file():
            files[str(path.relative_to(ROOT))] = path.read_text()
    payload = (
        json.dumps(files)
        + "\n"
        + json.dumps(
            dict(shared=fingerprints(), fits=fits, request=request,
                 batch_size=os.environ.get("SPIROB_BATCH_SIZE")), allow_nan=False
        )
        + "\n"
    )
    command = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oConnectTimeout=4",
        "-oStrictHostKeyChecking=yes",
        "-oUpdateHostKeys=no",
        "-oClearAllForwardings=yes",
        "-oForwardAgent=no",
        "-oServerAliveInterval=5",
        "-oServerAliveCountMax=2",
        host,
        COMMAND,
    ]
    with (
        tempfile.TemporaryFile(mode="w+") as errors,
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        ) as proc,
    ):
        timer = threading.Timer(20 if request is None else 1800, proc.kill)
        timer.start()
        result = None
        try:
            try:
                proc.stdin.write(payload)
                proc.stdin.close()
            except BrokenPipeError:
                pass
            for line in proc.stdout:
                if not line.startswith("TWIN "):
                    continue
                event = json.loads(line[5:])
                if "progress" in event:
                    progress(f"{host} · " + event["progress"])
                else:
                    result = event
            code = proc.wait()
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
        if code or result is None:
            errors.seek(0)
            detail = errors.read().strip().splitlines()
            raise RuntimeError(
                f"{host} unavailable. "
                + (detail[-1][:240] if detail else "Worker disconnected.")
            )
        if "error" in result:
            raise ValueError(f"{host} · " + result["error"])
        return result["result"]


def distributed(hosts, operation, cfg, geom, workers, progress, goal):
    """Split the initial routes, refine independently and rank across islands."""
    import numpy as np
    import preview
    import trajectory

    start = perf_counter()
    count = len(hosts)
    labels = [host or "Local" for host in hosts]
    progress("Searching on " + " + ".join(labels))

    def run(i, host):
        def update(message):
            name = "Local · " if host is None else ""
            progress(f"{count} machines · {name}{message}")

        return compute(
            host, operation, cfg, geom, workers, update, goal=goal, shard=(i, count)
        )

    completed, failed = {}, {}
    with ThreadPoolExecutor(max_workers=count) as pool:
        jobs = [pool.submit(run, i, h) for i, h in enumerate(hosts)]
        # Merge in dispatch order so network timing never breaks ranking ties.
        for i, job in enumerate(jobs):
            try:
                completed[i] = job.result()
            except (OSError, ValueError, RuntimeError) as exc:
                failed[i] = str(exc)
    if not completed:
        raise RuntimeError("Search failed. " + " · ".join(failed.values()))
    # Never silently omit a route family or retry on an unselected host.
    backup = next(iter(completed))
    owners = labels.copy()
    for i in failed:
        owners[i] = labels[backup]
        progress(f"Retrying {labels[i]}'s routes on {owners[i]}…")
        completed[i] = run(i, hosts[backup])

    choices = []
    shards = []
    for i in range(count):
        part = completed[i]
        shards.append(
            dict(
                server=owners[i],
                assigned=labels[i],
                error=failed.get(i),
                plans=len(part["trials"]),
                **part.get("search", {}),
            )
        )
        for trial in part["trials"]:
            score, shape = trial.pop("_rank")
            trial["compute"] = owners[i]
            choices.append((score, np.asarray(shape), trial))
    if not choices:
        if operation == "discover":
            from collections import Counter
            reasons = Counter()
            for part in completed.values():
                reasons.update(part.get("rejected", {}))
            if reasons:
                raise ValueError(preview.search_failure(reasons))
        raise ValueError(
            "No sustained contact with a clear release. Try another placement or speed."
        )
    result = dict(
        speed=cfg["speed"], shards=shards, compute=" + ".join(dict.fromkeys(owners))
    )
    if operation == "discover":
        result["trials"] = preview.select(choices, goal)
    else:
        candidates = [
            trajectory.Candidate(
                trajectory.Motion.from_trial(t), t["prediction"], shape, score
            )
            for score, shape, t in choices
        ]
        trials = {id(c): row[2] for c, row in zip(candidates, choices, strict=True)}
        selected = trajectory.diverse(candidates, 8, goal)
        result["trials"] = [trials[id(c)] for c in selected]
        result["distances"] = [
            [trajectory.distance(a, b) for b in selected] for a in selected
        ]
        result["search"] = {
            key: sum(s[key] for s in shards)
            for key in ("global_count", "candidates", "finalists")
        }
        result["search"].update(
            seed=shards[0]["seed"], elapsed_s=perf_counter() - start
        )
    return result


def compute(host, operation, cfg, geom, workers, progress, **options):
    if isinstance(host, list):
        if not 1 <= len(host) <= 8:
            raise ValueError("Select one to eight search machines.")
        for item in host:
            if item is not None:
                check_host(item)
        if len({item.lower() if item else None for item in host}) != len(host):
            raise ValueError("Select each machine only once.")
        if len(host) > 1 and operation in ("discover", "optimize"):
            return distributed(
                host, operation, cfg, geom, workers, progress, options["goal"]
            )
        host = host[0]
    if host is None:
        result = simulate(operation, cfg, geom, workers, progress, **options)
    else:
        keys = (
            "cylinder",
            "length_mm",
            "r20_side_z_mm",
            "r20_tip_offset_mm",
            "simulation_fit",
            "speed",
        )
        request = dict(
            operation=operation,
            workers=workers,
            cfg={k: cfg[k] for k in keys if k in cfg},
            geom={k: geom[k] for k in ("axis", "center_mm", "r20_balls_mm") if k in geom},
            **options,
        )
        progress(f"Starting simulation on {host}…")
        result = remote(host, request, progress)
    result["compute"] = host or "Local"
    return result


def emit(**event):
    print("TWIN " + json.dumps(event, allow_nan=False), flush=True)


def worker():
    job = json.loads(input())
    for name, digest in fingerprints().items():
        if job["shared"][name] != digest:
            raise ValueError(f"Twin version mismatch in {name}")
    import mpc  # noqa: F401 -- check simulation dependencies during the probe
    import plant
    import preview

    if preview.fits() != job["fits"]:
        raise ValueError("Material options differ")
    for fit in job["fits"]:
        plant.parameters(fit)
    if job["request"] is None:
        return dict(fits=job["fits"])
    # One host thread captures the graph. Candidate articulations run together on GPU.
    if job.get("batch_size") is not None:
        os.environ["SPIROB_BATCH_SIZE"] = job["batch_size"]
    job["request"]["workers"] = 1
    return simulate(**job["request"], progress=lambda message: emit(progress=message))


if __name__ == "__main__":
    try:
        emit(result=worker())
    except Exception as exc:
        emit(error=str(exc))
