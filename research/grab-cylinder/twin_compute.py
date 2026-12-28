"""Run only simulation requests locally or on a persistent SSH twin worker."""

from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import lru_cache
from hashlib import sha256
import json
from multiprocessing import get_context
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
twin_compute.py worker_service.py preview.py trajectory.py mpc.py rig_plan.py cylinder_r20.py
release_cem.py
tip_feedback.py tip_twin.py
rig.py batch.py goals.py opposite.py plant.py policy.py target.py task.py posture.py path_rollout.py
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

    if operation == "release_origin":
        import release_cem
        return release_cem.freeze(cfg, geom, **options)
    if operation == "release_rows":
        import release_cem
        return release_cem.score_rows(cfg, geom, **options)
    if operation == "release_cem":
        import release_cem
        return release_cem.optimize(cfg, geom, progress=progress, **options)
    if operation == "tip_tracking":
        import tip_twin
        return tip_twin.prepare(cfg, geom, **options)
    if operation == "path_rollout":
        import path_rollout

        return path_rollout.run(cfg, geom, **options)

    if operation == "posture_rows":
        import posture
        arm = posture.Arm(posture.scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
        return dict(reports=posture.score_rows(arm, **options))
    if operation == "posture":
        import posture

        return posture.solve(cfg, geom, progress, **options)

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
        seed = options.get("seed", trajectory.SEARCH_SEED)
        try:
            result = trajectory.search(
                cfg, geom, trial["goal"], workers, selected_trial=trial,
                generations=4, population=32, progress=progress, seed=seed,
            )
        except trajectory.NoSolution as exc:
            if "seed" not in options:
                raise
            # Repeating a deterministic miss would just waste another host.
            return dict(trial=None, search=dict(seed=seed, reason=str(exc)))
        refined = result["trials"][0]
        if "seed" in options:
            return dict(trial=refined, rank=result["rank"], search=result["search"])
        return dict(trial=refined)
    if operation == "friction":
        return dict(reports=preview.friction_reports(
            cfg, geom, options["trials"], workers, [options["percent"]], progress
        ))
    args = cfg, geom, options["goal"], workers
    shard = options.get("shard")
    if operation == "optimize":
        return trajectory.search(*args, shard=shard, progress=progress)
    if operation == "discover":
        rejected = {}
        trials = preview.discover(*args, shard=shard, rejected=rejected, progress=progress,
                                  screen_only=options.get("screen_only", False))
        progress(f"Returning {len(trials)} plans…")
        return dict(trials=trials, speed=cfg["speed"], rejected=rejected)
    raise ValueError("Unknown simulation request")


# Serialize startup, upgrades and requests per SSH user. Only replace a
# container we own, and only between requests. No TCP port is exposed.
LAUNCH = r"""
set -eu
uid=$(id -u)
name=spirob-planner-$uid
exec 9>"${XDG_RUNTIME_DIR:-$HOME}/.spirob-planner.lock"
flock -x 9
# Planner workers inherit the image's Compose labels. SSH may use zsh.
candidates=$(docker ps --no-trunc --filter status=running --filter label=com.docker.compose.service=twin \
    --format '{{if not (.Label "spirob.planner.owner")}}{{.ID}}{{end}}')
viewer=
while IFS= read -r id; do
    [ -n "$id" ] || continue
    mounts=$(docker inspect -f '{{range .Mounts}}{{println .Destination}}{{end}}' "$id")
    printf '%s\n' "$mounts" | grep -Fxq /repo/numeric-rigidlink || continue
    if [ -n "$viewer" ]; then
        echo "Multiple SpiRob twins running. Leave one Compose twin service running on this host." >&2
        exit 1
    fi
    viewer=$id
done <<EOF
$candidates
EOF
if [ -z "$viewer" ]; then
    echo "No running SpiRob twin found. Start the Compose twin service on this host." >&2
    exit 1
fi
image=$(docker inspect -f '{{.Image}}' "$viewer")
worker=
fields='{{.Id}} {{index .Config.Labels "spirob.planner.owner"}} {{.State.Running}}:{{index .Config.Labels "spirob.planner.version"}}'
if info=$(docker inspect --type container -f "$fields" "$name" 2>/dev/null); then
    read -r worker owner live <<EOF
$info
EOF
    if [ "$owner" != "$uid" ]; then
        echo "Unmanaged container already uses $name" >&2
        exit 1
    fi
    if [ "$live" != "true:${viewer}:$version" ]; then
        if [ "${live%%:*}" = true ] && ! docker stop -t 5 "$worker" >/dev/null; then
            # It may already have exited between inspection and stop.
            if docker inspect --type container "$worker" >/dev/null 2>&1; then
                echo "Could not stop outdated planner $name" >&2
                exit 1
            fi
        fi
        # --rm can release the name after stop returns. Never relay to
        # the retiring container or repeat a request that already started.
        retries=50
        while docker inspect --type container "$name" >/dev/null 2>&1; do
            if [ "$retries" -eq 0 ]; then
                echo "Timed out waiting for Docker to remove $name" >&2
                exit 1
            fi
            retries=$((retries-1))
            sleep 0.1
        done
        worker=
    fi
fi
if [ -z "$worker" ]; then
    # Keep kole's second GPU primary. Match Docker and CUDA by UUID.
    gpus=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
    first=$(printf '%s\n' "$gpus" | awk '/^GPU-/ && ++n == 1')
    second=$(printf '%s\n' "$gpus" | awk '/^GPU-/ && ++n == 2')
    if [ -z "$first" ]; then
        echo "No NVIDIA GPU detected on the twin host." >&2
        exit 1
    fi
    if [ -n "$second" ]; then
        devices="\"device=$first,$second\""
        primary=$second
        helper=$first
    else
        devices="device=$first"
        primary=$first
        helper=
    fi
    worker=$(docker run --rm -d --name "$name" --network none --read-only --cap-drop ALL \
      --label "spirob.planner.owner=$uid" --label "spirob.planner.version=${viewer}:$version" \
      --user "$uid:$(id -g)" --tmpfs /tmp:exec,size=2g -e HOME=/tmp \
      --gpus "$devices" -e CUDA_VISIBLE_DEVICES="$primary" -e SPIROB_HELPER_GPU="$helper" \
      -e SPIROB_PLANNER_DEVICE=cuda:0 -e OPENBLAS_NUM_THREADS=1 \
      -e PLANNER_VERSION="$version" --volumes-from "${viewer}:ro" \
      --entrypoint python "$image" -Bu -c "$service" serve)
fi
docker exec -i "$worker" python -Bu -c "$service" relay
"""


def command(bundle, service):
    version = sha256(bundle.encode()).hexdigest()
    return f"version={version}\nservice={shlex.quote(service)}\n" + LAUNCH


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
    shared = fingerprints()
    bundle = json.dumps(dict(files=files, shared=shared), sort_keys=True)
    payload = json.dumps(
        dict(shared=shared, fits=fits, request=request,
             batch_size=os.environ.get("SPIROB_BATCH_SIZE"),
             gpu_count=os.environ.get("SPIROB_PLANNER_GPUS", "2")), allow_nan=False
    )
    ssh = [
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
        command(bundle, files["research/grab-cylinder/worker_service.py"]),
    ]
    with (
        tempfile.TemporaryFile(mode="w+") as errors,
        subprocess.Popen(
            ssh,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
        ) as proc,
    ):
        timer = threading.Timer(90 if request is None else 1800, proc.kill)
        timer.start()
        result = None
        try:
            try:
                proc.stdin.write(payload + "\n")
                proc.stdin.flush()
            except BrokenPipeError:
                pass
            for line in proc.stdout:
                if not line.startswith("TWIN "):
                    continue
                event = json.loads(line[5:])
                if "upload" in event:
                    progress(f"Loading planner on {host}…")
                    proc.stdin.write(bundle + "\n")
                    proc.stdin.flush()
                elif "progress" in event:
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
            detail = [line for line in errors.read().splitlines()
                      if line.strip() and "docker run --help" not in line]
            raise RuntimeError(
                f"{host} unavailable. "
                + (detail[-1][:240] if detail else "Worker disconnected.")
            )
        if "error" in result:
            raise ValueError(f"{host} · " + result["error"])
        return result["result"]


def _schedule(hosts, jobs, run, progress, *, checkpoint=lambda: None):
    """Keep one request per host in flight. Return results in job order."""
    ready = deque(hosts)
    queued = deque(range(len(jobs)))
    running = {}
    results = [None] * len(jobs)
    assigned, errors = {}, {}
    with ThreadPoolExecutor(max_workers=len(hosts)) as pool:
        while queued or running:
            while ready and queued:
                # Exiting the executor drains running workers without dispatching more.
                checkpoint()
                host, index = ready.popleft(), queued.popleft()
                assigned.setdefault(index, host or "Local")
                if index in errors:
                    progress(f"Retrying {assigned[index]}'s search on {host or 'Local'}…")
                running[pool.submit(run, host, jobs[index])] = (host, index)
            if not running:
                raise RuntimeError("Search failed. " + " · ".join(errors.values()))
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                host, index = running.pop(future)
                try:
                    result = future.result()
                except (OSError, ValueError, RuntimeError) as exc:
                    # Exclude this host from subsequent phases of the same search.
                    hosts.remove(host)
                    errors[index] = str(exc)
                    queued.appendleft(index)
                    continue
                ready.append(host)
                results[index] = dict(result, assigned=assigned[index], error=errors.get(index))
    return results


def distributed(hosts, operation, cfg, geom, workers, progress, **options):
    """Distribute independent simulations. Keep selection independent of completion order."""
    import numpy as np
    import preview
    import trajectory

    start = perf_counter()
    count = len(hosts)
    hosts = list(hosts)
    labels = [host or "Local" for host in hosts]
    progress("Searching on " + " + ".join(labels))

    def dispatch(task, jobs):
        def run(host, job):
            def update(message):
                name = "Local · " if host is None else ""
                progress(f"{len(hosts)} machines · {name}{message}")

            return compute(host, task, cfg, geom, workers, update, **job)

        return _schedule(hosts, jobs, run, progress)

    if operation == "refine":
        # Preserve the ordinary optimization as the first contender. Other
        # machines explore new mutations of the same selected trajectory.
        anchor = {k: v for k, v in options["trial"].items() if k not in ("frames", "comparison")}
        parts = dispatch(operation, [
            dict(trial=anchor, seed=trajectory.SEARCH_SEED + i) for i in range(count)
        ])
        valid = [p for p in parts if p["trial"] is not None]
        if not valid:
            raise trajectory.NoSolution(parts[0]["search"]["reason"])
        winner = max(valid, key=lambda p: tuple(p["rank"]))
        return dict(
            trial=winner["trial"], compute=winner["compute"], seed=winner["search"]["seed"],
            shards=[dict(server=p["compute"], assigned=p["assigned"], error=p["error"],
                         **p["search"]) for p in parts],
        )

    goal = options["goal"]
    blocks = count
    screening = operation == "discover"
    if screening:
        # Give faster machines more work without splitting a GPU batch into
        # tiny SSH requests. Keep roughly one two-GPU generation per job.
        routes = len(preview.route_batch(cfg, geom, goal))
        blocks *= max(1, round(routes / (32 * count)))
    completed = dispatch(operation, [
        dict(goal=goal, shard=(i, blocks), screen_only=screening) for i in range(blocks)
    ])
    progress("Comparing candidate holds…")
    choices = []
    shards = []
    reasons = Counter()
    for part in completed:
        reasons.update(part.get("rejected", {}))
        shards.append(
            dict(
                server=part["compute"],
                assigned=part["assigned"],
                error=part["error"],
                plans=len(part["trials"]),
                **part.get("search", {}),
            )
        )
        for trial in part["trials"]:
            score, shape = trial.pop("_rank")
            trial["compute"] = part["compute"]
            choices.append((score, np.asarray(shape), trial))
    if not choices:
        if reasons:
            raise ValueError(preview.search_failure(reasons))
        raise ValueError(
            "No sustained contact with a clear release. Try another placement or speed."
        )
    owners = [s["server"] for s in shards]
    result = dict(
        speed=cfg["speed"], shards=shards, compute=" + ".join(dict.fromkeys(owners))
    )
    if screening:
        choices.sort(key=lambda row: row[2]["_route"])
        for _, _, trial in choices:
            del trial["_route"]
        selected = preview.select(choices, goal)
        result.update(trials=selected, rejected=dict(reasons))
        # Run both checks after global selection. Never send preview frames
        # back over SSH just to replay the tendon commands.
        groups = min(len(selected), (len(hosts) + 1) // 2)
        compact = [{k: v for k, v in t.items() if k != "frames"} for t in selected]
        checks = [dict(percent=p, trials=compact[i::groups])
                  for i in range(groups) for p in (-1, 1)]
        for j, part in enumerate(dispatch("friction", checks)):
            for trial, report in zip(selected[j // 2::groups], part["reports"], strict=True):
                trial["prediction"].setdefault("friction_check", {}).update(report)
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


def distribute_rows(hosts, operation, cfg, geom, progress, options, counts=None, *, checkpoint=lambda: None):
    """One ordered population, with a work queue shared across selected hosts."""
    start = perf_counter()
    key = "paths" if operation == "path_rollout" else "rows"
    rows = options[key]
    width = max(1, (len(rows) + 2*len(hosts)-1)//(2*len(hosts)))
    jobs = [dict(options, **{key: rows[i:i+width]}) for i in range(0, len(rows), width)]

    def run(host, job):
        result = compute(host, operation, cfg, geom, 1, lambda _: None, **job)
        field = "traces" if key == "paths" else "reports"
        if len(result[field]) != len(job[key]):
            raise ValueError("Incomplete batch from twin worker")
        return result

    parts = _schedule(hosts, jobs, run, progress, checkpoint=checkpoint)
    if operation in ("posture_rows", "release_rows"):
        if counts is not None:
            for part in parts:
                counts[part["compute"]] += len(part["reports"])
        return [r for part in parts for r in part["reports"]]
    result = dict(parts[0])
    if any(p["state"] != result["state"] for p in parts):
        raise ValueError("Twin workers disagree on the initial material state.")
    counts = Counter()
    for part in parts:
        for device, count in part["device_rows"].items():
            counts[part["compute"]+"/"+device] += count
    result.update(traces=[t for p in parts for t in p["traces"]],
                  shards=[dict(host=p["compute"], worker_s=p.get("seconds"),
                               count=len(p["traces"])) for p in parts],
                  seconds=perf_counter()-start, device="distributed", device_rows=dict(counts))
    for k in ("saved_ticks", "total_ticks"):
        result[k] = sum(p[k] for p in parts)
    return result


def distributed_release(hosts, cfg, geom, progress, options):
    """Keep one CEM population, one frozen state and one surviving host pool."""
    import release_cem
    start = perf_counter()

    def freeze(machine, prefix):
        return compute(machine, "release_origin", cfg, geom, 1, progress, prefix=prefix)

    frozen, = _schedule(hosts, [options["prefix"]], freeze, progress)
    origin = {k: frozen[k] for k in ("state", "ticks", "start")}
    counts = Counter()

    def dispatch(paths):
        payload = dict(origin=origin, rows=[p.tolist() for p in paths])
        return distribute_rows(hosts, "release_rows", cfg, geom, progress, payload, counts)

    result = release_cem.optimize(cfg, geom, progress=progress, dispatch=dispatch, **options)
    result.update(seconds=perf_counter()-start, machine_rows=dict(counts))
    return result


def compute(host, operation, cfg, geom, workers, progress, *, checkpoint=lambda: None, **options):
    if isinstance(host, list):
        if not 1 <= len(host) <= 8:
            raise ValueError("Select one to eight search machines.")
        for item in host:
            if item is not None:
                check_host(item)
        if len({item.lower() if item else None for item in host}) != len(host):
            raise ValueError("Select each machine only once.")
        if len(host) > 1 and operation == "release_cem":
            return distributed_release(list(host), cfg, geom, progress, options)
        if len(host) > 1 and operation == "path_rollout" and len(options["paths"]) > 1:
            return distribute_rows(list(host), operation, cfg, geom, progress, options,
                                   checkpoint=checkpoint)
        if len(host) > 1 and operation == "posture" and options.get("requests"):
            import posture
            arm = posture.Arm(posture.scene(cfg, geom), fit=cfg.get("simulation_fit", "vfp"))
            def dispatch(rows, final):
                payload = dict(rows=[(q.tolist(), f.tolist()) for q,f in rows],
                               sign=options["sign"], final=final)
                return distribute_rows(list(host), "posture_rows", cfg, geom, progress, payload,
                                       checkpoint=checkpoint)
            return posture.conditioned(arm, progress=progress, dispatch=dispatch, **options)
        if len(host) > 1 and operation in ("discover", "optimize", "refine"):
            return distributed(
                host, operation, cfg, geom, workers, progress, **options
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
            "rest_bends",
            "target_limit_kgf",
            "point_tip",
            "tip_extension_mm",
            "speed",
        )
        request = dict(
            operation=operation,
            workers=workers,
            cfg={k: cfg[k] for k in keys if k in cfg},
            geom={k: geom[k] for k in ("axis", "center_mm", "r20_balls_mm") if k in geom},
            **options,
        )
        progress(f"Connecting to {host} · Waiting for the twin…")
        result = remote(host, request, progress)
    result["compute"] = host or "Local"
    return result


def _pin_helper():
    # This initializer must run before the spawned process imports plant.
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.pop("SPIROB_HELPER_GPU")
    import warp as wp

    wp.config.enable_backward = False


@lru_cache(maxsize=1)
def _helper_pool():
    # Forking would inherit the parent CUDA context and capture stream.
    return ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=_pin_helper)


def warmup():
    """Compile the CUDA kernels without retaining an experiment trajectory."""
    import numpy as np
    from opposite import case
    from plant import Arm

    arm = Arm(case())
    forces = np.zeros((32, 6))
    poses, _ = arm.advance(forces)
    arm.surface(poses)


def worker(job, progress):
    if progress:
        progress("Verifying solver and material files…")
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
    count = job.get("gpu_count", "2")
    if count not in ("1", "2"):
        raise ValueError("Set SPIROB_PLANNER_GPUS to 1 or 2.")
    dual = count == "2" and bool(os.getenv("SPIROB_HELPER_GPU"))
    if job["request"] is None:
        return dict(fits=job["fits"], gpus=2 if dual else 1)
    import goals

    if job.get("batch_size") is None:
        os.environ.pop("SPIROB_BATCH_SIZE", None)
    else:
        os.environ["SPIROB_BATCH_SIZE"] = job["batch_size"]
    helper = None
    if dual:
        helper = goals.BatchHelper(_helper_pool())
    token = goals.batch_helper.set(helper)
    try:
        result = simulate(**dict(job["request"], workers=1), progress=progress)
    finally:
        goals.batch_helper.reset(token)
        if helper and helper.failed:
            helper.pool.shutdown(wait=False, cancel_futures=True)
            _helper_pool.cache_clear()
    if progress and helper:
        if helper.failed:
            progress("Second GPU unavailable. Retried on the primary GPU.")
        elif helper.completed:
            progress(f"Second GPU completed {helper.completed} batches")
    return result
